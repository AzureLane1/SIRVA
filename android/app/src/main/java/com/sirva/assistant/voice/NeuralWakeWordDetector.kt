package com.sirva.assistant.voice

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

data class NeuralWakeResult(
    val triggered: Boolean,
    val wakePhrase: String,
    val frameProb: Float,
    val integratedConfidence: Float,
    val heySirvaProb: Float,
    val sirvaProb: Float,
    val isTrained: Boolean
)

/**
 * Temporal Integration engine over frame-level neural wake probabilities:
 *   S_t = alpha * S_{t-1} + (1 - alpha) * p_t
 *   M_t = (1 / W) * sum(p_{t-W+1..t})
 *   C_t = 0.55 * S_t + 0.45 * M_t
 * Requires >= minActiveFrames sustained activations + refractory cooldown to prevent false triggers.
 */
class TemporalIntegrator(
    private val windowSize: Int = 8,
    private val alpha: Float = 0.65f,
    private val triggerThreshold: Float = 0.72f,
    private val minActiveFrames: Int = 3,
    private val cooldownMs: Long = 1800L
) {
    private val history = ArrayDeque<Float>()
    private var ema: Float = 0f
    private var activeStreak: Int = 0
    private var cooldownUntilMs: Long = 0L

    fun reset() {
        history.clear()
        ema = 0f
        activeStreak = 0
    }

    fun update(frameProb: Float, nowMs: Long = System.currentTimeMillis()): Pair<Float, Boolean> {
        val p = frameProb.coerceIn(0f, 1f)
        if (history.size >= windowSize) history.removeFirst()
        history.addLast(p)

        ema = alpha * ema + (1f - alpha) * p
        val winMean = history.sum() / history.size.toFloat()
        val confidence = 0.55f * ema + 0.45f * winMean

        if (p >= triggerThreshold * 0.65f) {
            activeStreak++
        } else {
            activeStreak = 0
        }

        var triggered = false
        if (nowMs >= cooldownUntilMs &&
            history.size >= minActiveFrames &&
            activeStreak >= minActiveFrames &&
            confidence >= triggerThreshold
        ) {
            triggered = true
            cooldownUntilMs = nowMs + cooldownMs
            reset()
        }
        return Pair(confidence, triggered)
    }
}

/**
 * Deep Neural Network 'Hey Sirva' / 'Sirva' waveform wake-word detector on Android.
 * Runs a 40-band Log-Mel FFT frontend + 4-layer Depthwise-Separable 2D CNN (loaded from
 * shared `assets/hey_sirva_weights.json`) + TemporalIntegrator directly on 16 kHz PCM samples!
 */
class NeuralWakeWordDetector(
    weightsJson: String? = null,
    private val sampleRate: Int = 16000,
    private val frameSamples: Int = 480,
    triggerThreshold: Float = 0.92f,
    private val inferStrideFrames: Int = 3
) {
    private val nFft = 512
    private val nBins = nFft / 2 + 1
    private val nMels = 40
    private val windowFrames = 32

    private val hannWindow = FloatArray(frameSamples) { i ->
        (0.5 * (1.0 - cos(2.0 * PI * i / (frameSamples - 1)))).toFloat()
    }
    private val melFb = buildMelFilterbank()
    private val ring = Array(nMels) { FloatArray(windowFrames) { -10f } }
    private var stepCounter = 0

    // DS-CNN weights (loaded from shared Python/Android JSON or deterministic base)
    var isTrained: Boolean = false
        private set
    private lateinit var c1W: FloatArray   // [16 * 1 * 3 * 3]
    private lateinit var c1B: FloatArray   // [16]
    private lateinit var dw2W: FloatArray  // [16 * 3 * 3]
    private lateinit var dw2B: FloatArray  // [16]
    private lateinit var pw2W: FloatArray  // [24 * 16]
    private lateinit var pw2B: FloatArray  // [24]
    private lateinit var dw3W: FloatArray  // [24 * 3 * 3]
    private lateinit var dw3B: FloatArray  // [24]
    private lateinit var pw3W: FloatArray  // [32 * 24]
    private lateinit var pw3B: FloatArray  // [32]
    private lateinit var fc1W: FloatArray  // [24 * 32]
    private lateinit var fc1B: FloatArray  // [24]
    private lateinit var fc2W: FloatArray  // [4 * 24]
    private lateinit var fc2B: FloatArray  // [4]

    private val enrolledEmbeddings = ArrayList<FloatArray>()
    val integrator = TemporalIntegrator(triggerThreshold = triggerThreshold, minActiveFrames = 4)

    var lastResult = NeuralWakeResult(false, "", 0f, 0f, 0f, 0f, false)
        private set

    init {
        if (!weightsJson.isNullOrBlank() && loadFromJson(weightsJson)) {
            // Loaded shared weights cleanly
        } else {
            initFallbackWeights()
        }
    }

    private fun flattenJson(arr: JSONArray, out: ArrayList<Float>) {
        for (i in 0 until arr.length()) {
            val item = arr.get(i)
            if (item is JSONArray) flattenJson(item, out)
            else out.add((item as Number).toFloat())
        }
    }

    private fun readFlat(obj: JSONObject, key: String): FloatArray {
        val list = ArrayList<Float>()
        flattenJson(obj.getJSONArray(key), list)
        return list.toFloatArray()
    }

    private fun loadFromJson(jsonText: String): Boolean {
        return try {
            val root = JSONObject(jsonText)
            val w = root.getJSONObject("weights")
            c1W = readFlat(w, "c1_w"); c1B = readFlat(w, "c1_b")
            dw2W = readFlat(w, "dw2_w"); dw2B = readFlat(w, "dw2_b")
            pw2W = readFlat(w, "pw2_w"); pw2B = readFlat(w, "pw2_b")
            dw3W = readFlat(w, "dw3_w"); dw3B = readFlat(w, "dw3_b")
            pw3W = readFlat(w, "pw3_w"); pw3B = readFlat(w, "pw3_b")
            fc1W = readFlat(w, "fc1_w"); fc1B = readFlat(w, "fc1_b")
            fc2W = readFlat(w, "fc2_w"); fc2B = readFlat(w, "fc2_b")
            isTrained = root.optBoolean("is_trained", false)
            true
        } catch (_: Exception) {
            false
        }
    }

    private fun initFallbackWeights() {
        var seed = 2026L
        fun nextRand(scale: Float): Float {
            seed = (seed * 6364136223846793005L + 1442695040888963407L)
            val u = (((seed ushr 33) and 0x7FFFFFFFL).toFloat() / 0x7FFFFFFFL.toFloat()) * 2f - 1f
            return u * scale
        }
        c1W = FloatArray(16 * 9) { nextRand(0.35f) }; c1B = FloatArray(16)
        dw2W = FloatArray(16 * 9) { nextRand(0.35f) }; dw2B = FloatArray(16)
        pw2W = FloatArray(24 * 16) { nextRand(0.25f) }; pw2B = FloatArray(24)
        dw3W = FloatArray(24 * 9) { nextRand(0.35f) }; dw3B = FloatArray(24)
        pw3W = FloatArray(32 * 24) { nextRand(0.20f) }; pw3B = FloatArray(32)
        fc1W = FloatArray(24 * 32) { nextRand(0.20f) }; fc1B = FloatArray(24)
        fc2W = FloatArray(4 * 24) { nextRand(0.20f) }
        fc2B = floatArrayOf(0.8f, 0.4f, -0.6f, -0.6f)
        isTrained = false
    }

    private fun hzToMel(hz: Double) = 2595.0 * log10(1.0 + hz / 700.0)
    private fun melToHz(mel: Double) = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

    private fun buildMelFilterbank(): Array<FloatArray> {
        val mMin = hzToMel(60.0)
        val mMax = hzToMel(min(7600.0, sampleRate / 2.0))
        val bins = IntArray(nMels + 2) { i ->
            val mel = mMin + (mMax - mMin) * i / (nMels + 1)
            val hz = melToHz(mel)
            ((nFft + 1) * hz / sampleRate).toInt().coerceIn(0, nBins - 1)
        }
        val fb = Array(nMels) { FloatArray(nBins) }
        for (m in 1..nMels) {
            val l = bins[m - 1]
            val c = max(l + 1, bins[m]).coerceAtMost(nBins - 1)
            val r = max(c + 1, bins[m + 1]).coerceAtMost(nBins - 1)
            for (k in l until c) fb[m - 1][k] = (k - l).toFloat() / max(1, c - l)
            for (k in c until r) fb[m - 1][k] = (r - k).toFloat() / max(1, r - c)
        }
        return fb
    }

    // Radix-2 Cooley-Tukey FFT on 512 real samples -> power spectrum[257]
    private fun powerSpectrum512(input: FloatArray): FloatArray {
        val re = FloatArray(nFft)
        val im = FloatArray(nFft)
        val n = min(input.size, nFft)
        for (i in 0 until n) re[i] = input[i]

        var j = 0
        for (i in 1 until nFft) {
            var bit = nFft shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
            }
        }
        var len = 2
        while (len <= nFft) {
            val ang = -2.0 * PI / len
            val wRe = cos(ang).toFloat()
            val wIm = sin(ang).toFloat()
            var i = 0
            while (i < nFft) {
                var curRe = 1f; var curIm = 0f
                for (k in 0 until len / 2) {
                    val uRe = re[i + k]; val uIm = im[i + k]
                    val vRe = re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm
                    val vIm = re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe
                    re[i + k] = uRe + vRe; im[i + k] = uIm + vIm
                    re[i + k + len / 2] = uRe - vRe; im[i + k + len / 2] = uIm - vIm
                    val nRe = curRe * wRe - curIm * wIm
                    curIm = curRe * wIm + curIm * wRe
                    curRe = nRe
                }
                i += len
            }
            len = len shl 1
        }
        return FloatArray(nBins) { k -> re[k] * re[k] + im[k] * im[k] }
    }

    private fun pushFrameLogMel(frame: FloatArray): FloatArray {
        val pre = FloatArray(frameSamples)
        val n = min(frame.size, frameSamples)
        if (n > 0) {
            pre[0] = frame[0] * hannWindow[0]
            for (i in 1 until n) {
                pre[i] = (frame[i] - 0.97f * frame[i - 1]) * hannWindow[i]
            }
        }
        val power = powerSpectrum512(pre)
        for (m in 0 until nMels) {
            val row = ring[m]
            System.arraycopy(row, 1, row, 0, windowFrames - 1)
            var energy = 0f
            val fbRow = melFb[m]
            for (k in 0 until nBins) energy += fbRow[k] * power[k]
            row[windowFrames - 1] = ln(max(energy, 1e-6f))
        }
        // CMVN into flat [nMels * windowFrames]
        var sum = 0.0
        for (m in 0 until nMels) for (t in 0 until windowFrames) sum += ring[m][t]
        val mean = (sum / (nMels * windowFrames)).toFloat()
        var sq = 0.0
        for (m in 0 until nMels) for (t in 0 until windowFrames) {
            val d = ring[m][t] - mean
            sq += d * d
        }
        val invStd = 1f / (sqrt(sq / (nMels * windowFrames)).toFloat() + 1e-5f)
        val norm = FloatArray(nMels * windowFrames)
        var idx = 0
        for (m in 0 until nMels) for (t in 0 until windowFrames) {
            norm[idx++] = (ring[m][t] - mean) * invStd
        }
        return norm
    }

    private fun forwardDSCNN(melFlat: FloatArray): Pair<FloatArray, FloatArray> {
        // Layer 1: Conv2D 3x3 stride 2 -> (16, 20, 16)
        val h1H = 20; val h1W = 16
        val h1 = FloatArray(16 * h1H * h1W)
        for (oc in 0 until 16) {
            val b = c1B[oc]
            val wBase = oc * 9
            for (oh in 0 until h1H) {
                val ih0 = oh * 2 - 1
                for (ow in 0 until h1W) {
                    val iw0 = ow * 2 - 1
                    var acc = b
                    for (kh in 0 until 3) {
                        val ih = ih0 + kh
                        if (ih !in 0 until nMels) continue
                        val rowOff = ih * windowFrames
                        for (kw in 0 until 3) {
                            val iw = iw0 + kw
                            if (iw in 0 until windowFrames) {
                                acc += melFlat[rowOff + iw] * c1W[wBase + kh * 3 + kw]
                            }
                        }
                    }
                    h1[(oc * h1H + oh) * h1W + ow] = max(0f, acc)
                }
            }
        }

        // Layer 2: Depthwise 3x3 stride 2 (16, 10, 8) + Pointwise 1x1 -> (24, 10, 8)
        val h2H = 10; val h2W = 8
        val dw2 = FloatArray(16 * h2H * h2W)
        for (c in 0 until 16) {
            val b = dw2B[c]; val wBase = c * 9; val inOff = c * h1H * h1W
            for (oh in 0 until h2H) {
                val ih0 = oh * 2 - 1
                for (ow in 0 until h2W) {
                    val iw0 = ow * 2 - 1
                    var acc = b
                    for (kh in 0 until 3) {
                        val ih = ih0 + kh
                        if (ih !in 0 until h1H) continue
                        for (kw in 0 until 3) {
                            val iw = iw0 + kw
                            if (iw in 0 until h1W) acc += h1[inOff + ih * h1W + iw] * dw2W[wBase + kh * 3 + kw]
                        }
                    }
                    dw2[(c * h2H + oh) * h2W + ow] = max(0f, acc)
                }
            }
        }
        val h2 = FloatArray(24 * h2H * h2W)
        for (oc in 0 until 24) {
            val b = pw2B[oc]; val wBase = oc * 16
            for (s in 0 until h2H * h2W) {
                var acc = b
                for (ic in 0 until 16) acc += dw2[ic * h2H * h2W + s] * pw2W[wBase + ic]
                h2[oc * h2H * h2W + s] = max(0f, acc)
            }
        }

        // Layer 3: Depthwise 3x3 stride 2 (24, 5, 4) + Pointwise 1x1 -> (32, 5, 4) -> GlobalAvgPool(32)
        val h3H = 5; val h3W = 4
        val dw3 = FloatArray(24 * h3H * h3W)
        for (c in 0 until 24) {
            val b = dw3B[c]; val wBase = c * 9; val inOff = c * h2H * h2W
            for (oh in 0 until h3H) {
                val ih0 = oh * 2 - 1
                for (ow in 0 until h3W) {
                    val iw0 = ow * 2 - 1
                    var acc = b
                    for (kh in 0 until 3) {
                        val ih = ih0 + kh
                        if (ih !in 0 until h2H) continue
                        for (kw in 0 until 3) {
                            val iw = iw0 + kw
                            if (iw in 0 until h2W) acc += h2[inOff + ih * h2W + iw] * dw3W[wBase + kh * 3 + kw]
                        }
                    }
                    dw3[(c * h3H + oh) * h3W + ow] = max(0f, acc)
                }
            }
        }
        val pooled = FloatArray(32)
        val spatial = h3H * h3W
        for (oc in 0 until 32) {
            val b = pw3B[oc]; val wBase = oc * 24
            var sum = 0f
            for (s in 0 until spatial) {
                var acc = b
                for (ic in 0 until 24) acc += dw3[ic * spatial + s] * pw3W[wBase + ic]
                sum += max(0f, acc)
            }
            pooled[oc] = sum / spatial.toFloat()
        }

        // Dense 32 -> 24 (ReLU) -> 4 (Softmax)
        val emb = FloatArray(24) { o ->
            var acc = fc1B[o]
            val base = o * 32
            for (i in 0 until 32) acc += pooled[i] * fc1W[base + i]
            max(0f, acc)
        }
        val logits = FloatArray(4) { o ->
            var acc = fc2B[o]
            val base = o * 24
            for (i in 0 until 24) acc += emb[i] * fc2W[base + i]
            acc
        }
        val maxL = logits.maxOrNull() ?: 0f
        val probs = FloatArray(4)
        var sumExp = 0f
        for (i in 0 until 4) {
            probs[i] = exp((logits[i] - maxL).toDouble()).toFloat()
            sumExp += probs[i]
        }
        for (i in 0 until 4) probs[i] /= (sumExp + 1e-9f)

        // Personal voice enrollment boost if user enrolled 'Hey Sirva'
        if (enrolledEmbeddings.isNotEmpty()) {
            var eNorm = 0f
            for (v in emb) eNorm += v * v
            eNorm = sqrt(eNorm) + 1e-8f
            var bestSim = 0f
            for (ref in enrolledEmbeddings) {
                var dot = 0f; var rNorm = 0f
                for (i in emb.indices) { dot += emb[i] * ref[i]; rNorm += ref[i] * ref[i] }
                val sim = dot / (eNorm * (sqrt(rNorm) + 1e-8f))
                if (sim > bestSim) bestSim = sim
            }
            if (bestSim > 0.82f) {
                probs[2] = min(0.99f, probs[2] + min(0.55f, (bestSim - 0.80f) * 2.5f))
                val s = probs.sum() + 1e-9f
                for (i in 0 until 4) probs[i] /= s
            }
        }
        return Pair(probs, emb)
    }

    fun reset() {
        for (row in ring) row.fill(-10f)
        integrator.reset()
        stepCounter = 0
    }

    fun processFrame(frame: FloatArray, nowMs: Long = System.currentTimeMillis()): NeuralWakeResult {
        val mel = pushFrameLogMel(frame)
        stepCounter++
        if (stepCounter % inferStrideFrames != 0) return lastResult

        val (probs, _) = forwardDSCNN(mel)
        val pHey = probs[2]
        val pSirva = probs[3]
        val pWake = min(1f, pHey + pSirva)

        val (conf, fired) = integrator.update(pWake, nowMs)
        val canFire = isTrained || enrolledEmbeddings.isNotEmpty()
        val triggered = fired && canFire
        val phrase = if (triggered) (if (pHey >= pSirva) "hey sirva" else "sirva") else ""

        lastResult = NeuralWakeResult(triggered, phrase, pWake, conf, pHey, pSirva, isTrained)
        return lastResult
    }

    fun enrollWaveform(waveform: FloatArray): Int {
        reset()
        var mel = FloatArray(nMels * windowFrames)
        var pos = 0
        while (pos + frameSamples <= waveform.size) {
            mel = pushFrameLogMel(waveform.copyOfRange(pos, pos + frameSamples))
            pos += frameSamples
        }
        val (_, emb) = forwardDSCNN(mel)
        enrolledEmbeddings.add(emb)
        if (enrolledEmbeddings.size > 12) enrolledEmbeddings.removeAt(0)
        return enrolledEmbeddings.size
    }
}
