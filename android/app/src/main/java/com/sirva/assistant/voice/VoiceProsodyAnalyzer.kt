package com.sirva.assistant.voice

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class VoiceToneProfile(
    val tone: String,
    val confidence: Float,
    val pitchHz: Float,
    val energyDb: Float,
    val speechRateSps: Float,
    val promptHint: String
)

/**
 * Real-time Android acoustic voice tone & prosody analyzer operating on 16 kHz PCM samples.
 * Mirrors Windows sirva/voice/prosody.py (RAVDESS / CREMA-D prosody feature set).
 */
object VoiceProsodyAnalyzer {
    private val toneHints = mapOf(
        "calm" to "User sounds calm and conversational — respond naturally and warmly.",
        "curious" to "User sounds curious/inquisitive — give a clear, helpful explanation.",
        "excited" to "User sounds upbeat/excited — match their positive energy concisely!",
        "urgent" to "User sounds rushed/urgent — be extra brief, direct, and execute immediately.",
        "frustrated" to "User sounds tense or frustrated — stay calm, empathetic, and solve the issue fast.",
        "whisper" to "User is speaking softly/whispering — keep your reply gentle and concise.",
        "tired" to "User sounds low-energy/tired — keep your response soothing and brief."
    )

    private fun estimateFrameF0(samples: FloatArray, start: Int, len: Int, sampleRate: Int): Float {
        if (len < 128 || start + len > samples.size) return 0f
        var mean = 0.0
        for (i in 0 until len) mean += samples[start + i]
        mean /= len

        var energy = 0.0
        val centered = FloatArray(len)
        for (i in 0 until len) {
            val v = (samples[start + i] - mean).toFloat()
            centered[i] = v
            energy += v * v
        }
        if (energy < 1e-6) return 0f

        val lagMin = max(1, sampleRate / 420)
        val lagMax = min(len - 1, sampleRate / 75)
        var bestLag = 0
        var bestCorr = 0.0
        for (lag in lagMin until lagMax) {
            var num = 0.0
            for (i in 0 until (len - lag)) {
                num += centered[i] * centered[i + lag]
            }
            val norm = num / energy
            if (norm > bestCorr) {
                bestCorr = norm
                bestLag = lag
            }
        }
        return if (bestCorr >= 0.35 && bestLag > 0) sampleRate.toFloat() / bestLag.toFloat() else 0f
    }

    fun analyze(pcmFloat: FloatArray, sampleRate: Int = 16000, transcript: String = ""): VoiceToneProfile {
        if (pcmFloat.size < sampleRate / 8) {
            return VoiceToneProfile("calm", 0.5f, 0f, -30f, 0f, toneHints["calm"]!!)
        }

        var sumSq = 0.0
        for (v in pcmFloat) sumSq += v * v
        val rmsAll = sqrt(sumSq / pcmFloat.size + 1e-12).toFloat()
        val frameLen = (sampleRate * 0.03f).toInt()
        val hop = (sampleRate * 0.02f).toInt()
        val activeThresh = max(0.002f, rmsAll * 0.35f)

        val f0s = ArrayList<Float>()
        val activeRms = ArrayList<Float>()
        val env = ArrayList<Float>()

        var pos = 0
        while (pos + frameLen <= pcmFloat.size) {
            var s = 0.0
            for (i in 0 until frameLen) {
                val x = pcmFloat[pos + i]
                s += x * x
            }
            val fRms = sqrt(s / frameLen + 1e-12).toFloat()
            env.add(fRms)
            if (fRms >= activeThresh) {
                activeRms.add(fRms)
                val f0 = estimateFrameF0(pcmFloat, pos, frameLen, sampleRate)
                if (f0 > 0f) f0s.add(f0)
            }
            pos += hop
        }

        val meanActiveRms = if (activeRms.isNotEmpty()) activeRms.average().toFloat() else rmsAll
        val activeDb = (20.0 * log10(max(meanActiveRms.toDouble(), 1e-6))).toFloat()

        val pitchHz = if (f0s.isNotEmpty()) {
            val sorted = f0s.sorted()
            sorted[sorted.size / 2]
        } else 0f

        val pitchStd = if (f0s.size >= 3) {
            val m = f0s.average()
            sqrt(f0s.map { (it - m) * (it - m) }.average()).toFloat()
        } else 0f

        val pitchSlope = if (f0s.size >= 4) {
            val mid = f0s.size / 2
            (f0s.subList(mid, f0s.size).average() - f0s.subList(0, mid).average()).toFloat()
        } else 0f

        // Syllable pulse rate via envelope peaks
        val envMean = if (env.isNotEmpty()) env.average().toFloat() else 0f
        var peaks = 0
        var lastPeak = -4
        var activeFrames = 0
        for (i in 1 until env.size - 1) {
            if (env[i] > envMean * 0.45f) activeFrames++
            if (env[i] > envMean * 1.15f && env[i] >= env[i - 1] && env[i] > env[i + 1] && i - lastPeak >= 4) {
                peaks++
                lastPeak = i
            }
        }
        val activeSec = max(0.3f, activeFrames * 0.02f)
        val speechRate = min(10f, peaks / activeSec)

        val voicedRatio = f0s.size.toFloat() / max(1, activeRms.size).toFloat()
        val isQuestion = transcript.contains("?") || (pitchSlope >= 18f && pitchHz > 0f)

        var tone = "calm"
        var conf = 0.68f
        when {
            activeDb <= -33f || (activeDb <= -27.5f && voicedRatio < 0.25f) -> {
                tone = "whisper"; conf = 0.82f
            }
            activeDb >= -13.5f && speechRate >= 4.2f -> {
                if (pitchStd >= 28f && pitchHz >= 175f) {
                    tone = "excited"; conf = 0.78f
                } else {
                    tone = "urgent"; conf = 0.76f
                }
            }
            speechRate >= 5.0f -> {
                tone = "urgent"; conf = 0.74f
            }
            pitchStd >= 34f && activeDb >= -20f -> {
                tone = "excited"; conf = 0.76f
            }
            isQuestion -> {
                tone = "curious"; conf = 0.74f
            }
            speechRate in 0.1f..2.3f && pitchStd <= 12f && activeDb <= -24f -> {
                tone = "tired"; conf = 0.70f
            }
        }

        return VoiceToneProfile(
            tone = tone,
            confidence = conf,
            pitchHz = pitchHz,
            energyDb = activeDb,
            speechRateSps = speechRate,
            promptHint = toneHints[tone] ?: toneHints["calm"]!!
        )
    }
}
