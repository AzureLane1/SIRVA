package com.tuffy.assistant.voice

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import com.tuffy.assistant.R
import com.tuffy.assistant.ui.MainActivity
import kotlin.concurrent.thread
import kotlin.math.sqrt

/**
 * Foreground Microphone Service keeping Tuffy's 'Hey Tuffy' DS-CNN waveform detector
 * + Temporal Integration alive in the background on Android.
 */
class TuffyVoiceService : Service() {

    companion object {
        const val CHANNEL_ID = "tuffy_voice_channel"
        const val ACTION_WAKE_TRIGGERED = "com.tuffy.assistant.WAKE_TRIGGERED"
        const val ACTION_AUDIO_TELEMETRY = "com.tuffy.assistant.AUDIO_TELEMETRY"
        const val EXTRA_WAKE_PHRASE = "wake_phrase"
        const val EXTRA_NEURAL_CONF = "neural_conf"
        const val EXTRA_LEVEL = "audio_level"
    }

    @Volatile
    private var running = false
    private var audioRecord: AudioRecord? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForeground(101, buildNotification())
        if (!running) {
            running = true
            startNeuralListeningLoop()
        }
        return START_STICKY
    }

    override fun onDestroy() {
        running = false
        try {
            audioRecord?.stop()
            audioRecord?.release()
        } catch (_: Exception) {}
        audioRecord = null
        super.onDestroy()
    }

    private fun startNeuralListeningLoop() {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            stopSelf()
            return
        }

        val weightsJson = try {
            assets.open("hey_tuffy_weights.json").bufferedReader().use { it.readText() }
        } catch (_: Exception) {
            null
        }
        val detector = NeuralWakeWordDetector(weightsJson = weightsJson)

        thread(start = true, isDaemon = true, name = "TuffyNeuralWake") {
            val sr = 16000
            val frameSamples = 480 // 30ms
            val minBuf = AudioRecord.getMinBufferSize(sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            val rec = AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                sr,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                maxOf(minBuf, frameSamples * 4)
            )
            audioRecord = rec
            if (rec.state != AudioRecord.STATE_INITIALIZED) return@thread

            val shortBuf = ShortArray(frameSamples)
            val floatBuf = FloatArray(frameSamples)
            var tick = 0
            try {
                rec.startRecording()
                while (running) {
                    val read = rec.read(shortBuf, 0, frameSamples)
                    if (read <= 0) continue
                    var sq = 0.0
                    for (i in 0 until read) {
                        val v = shortBuf[i] / 32768f
                        floatBuf[i] = v
                        sq += v * v
                    }
                    val rms = sqrt(sq / read).toFloat()
                    val res = detector.processFrame(floatBuf)
                    tick++
                    if (tick % 3 == 0) {
                        sendBroadcast(
                            Intent(ACTION_AUDIO_TELEMETRY).setPackage(packageName)
                                .putExtra(EXTRA_LEVEL, (rms * 14f).coerceIn(0f, 1f))
                                .putExtra(EXTRA_NEURAL_CONF, res.integratedConfidence)
                        )
                    }
                    if (res.triggered) {
                        sendBroadcast(
                            Intent(ACTION_WAKE_TRIGGERED).setPackage(packageName)
                                .putExtra(EXTRA_WAKE_PHRASE, res.wakePhrase)
                                .putExtra(EXTRA_NEURAL_CONF, res.integratedConfidence)
                        )
                    }
                }
            } catch (_: Exception) {
            } finally {
                try { rec.stop() } catch (_: Exception) {}
                try { rec.release() } catch (_: Exception) {}
            }
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(CHANNEL_ID, "Tuffy Voice Assistant", NotificationManager.IMPORTANCE_LOW)
            ch.description = "Hands-free 'Hey Tuffy' deep neural wake-word listening"
            getSystemService(NotificationManager::class.java).createNotificationChannel(ch)
        }
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_tuffy_launcher)
            .setContentTitle("Tuffy is listening")
            .setContentText("Say \"Hey Tuffy\" anytime • Neural wake active")
            .setContentIntent(openIntent)
            .setOngoing(true)
            .build()
    }
}
