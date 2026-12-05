package com.sirva.assistant

import com.sirva.assistant.tools.SiriTools
import com.sirva.assistant.voice.AccentNormalizer
import com.sirva.assistant.voice.NeuralWakeWordDetector
import com.sirva.assistant.voice.TemporalIntegrator
import com.sirva.assistant.voice.VoiceProsodyAnalyzer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.sin

class SirvaAndroidTests {

    @Test
    fun temporalIntegratorRejectsSpikeAndTriggersOnSustainedHeySirva() {
        val integ = TemporalIntegrator(windowSize = 6, alpha = 0.6f, triggerThreshold = 0.72f, minActiveFrames = 3, cooldownMs = 2000L)
        val (_, f1) = integ.update(0.95f, 1000L)
        assertFalse(f1)
        val (c2, f2) = integ.update(0.05f, 1100L)
        assertFalse(f2)
        assertTrue(c2 < 0.72f)

        var fired = false
        for (i in 0 until 8) {
            val (conf, trig) = integ.update(0.92f, 2000L + i * 90L)
            if (trig) {
                assertTrue(conf >= 0.72f)
                fired = true
                break
            }
        }
        assertTrue(fired)
    }

    @Test
    fun neuralWakeDetectorLoadsSharedWeightsAndProcessesWaveformFrames() {
        val weightsFile = File("src/main/assets/hey_sirva_weights.json")
        val json = if (weightsFile.exists()) weightsFile.readText() else null
        val det = NeuralWakeWordDetector(weightsJson = json, inferStrideFrames = 1, triggerThreshold = 0.55f)

        val sr = 16000
        val wav = FloatArray(sr) { i ->
            val t = i.toDouble() / sr
            (0.25 * sin(2.0 * PI * 190.0 * t) + 0.12 * sin(2.0 * PI * 570.0 * t)).toFloat()
        }
        val count = det.enrollWaveform(wav)
        assertEquals(1, count)

        var peakConf = 0f
        var pos = 0
        while (pos + 480 <= wav.size) {
            val res = det.processFrame(wav.copyOfRange(pos, pos + 480))
            if (res.integratedConfidence > peakConf) peakConf = res.integratedConfidence
            pos += 480
        }
        assertTrue("Expected non-zero neural temporal confidence", peakConf > 0.25f)
    }

    @Test
    fun prosodyAnalyzerDistinguishesWhisper() {
        val soft = FloatArray(16000) { i -> (0.004 * sin(i * 0.15)).toFloat() }
        val prof = VoiceProsodyAnalyzer.analyze(soft, 16000)
        assertEquals("whisper", prof.tone)
    }

    @Test
    fun accentNormalizerHandlesAccentedWakeAndTaglishCommands() {
        assertEquals("hey sirva", AccentNormalizer.normalize("hey serva", true).normalized)
        assertEquals("open youtube", AccentNormalizer.normalize("oh you choose", false).normalized)
        assertEquals("open youtube", AccentNormalizer.normalize("open you tube", false).normalized)
        assertEquals("off study mode", AccentNormalizer.normalize("op study mode", false).normalized)
        assertEquals("what time is it", AccentNormalizer.normalize("anong oras na", false).normalized)
        val (wake, trailing) = AccentNormalizer.isWakePhrase("hey silva check battery health")
        assertTrue(wake)
        assertEquals("check battery health", trailing)

        // Common ASR misrecognitions when calling SIRVA
        val (wakeSarah, trailSarah) = AccentNormalizer.isWakePhrase("sarah")
        assertTrue(wakeSarah)
        assertEquals("", trailSarah)

        val (wakeCmd, trailCmd) = AccentNormalizer.isWakePhrase("sara check weather")
        assertTrue(wakeCmd)
        assertEquals("check weather", trailCmd)

        // Conversational hard negatives must NOT trigger
        val (negWake, _) = AccentNormalizer.isWakePhrase("my friend sarah went to school")
        assertFalse(negWake)
    }

    @Test
    fun siriToolsOfflineMathAndUnitConversionWork() {
        val m = SiriTools.calculateMath("15% of 200")
        assertTrue(m.ok)
        assertTrue(m.text.contains("30"))

        val c = SiriTools.convertUnits(100.0, "c", "f")
        assertTrue(c.ok)
        assertTrue(c.text.contains("212"))
    }
}
