package com.tuffy.assistant.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View
import kotlin.math.PI
import kotlin.math.sin

enum class WaveState { IDLE, LISTENING, THINKING, SPEAKING }

/**
 * 60 FPS Siri-inspired multi-ribbon neon animated sound wave view matching Windows Tuffy's UI.
 */
class SoundWaveView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var waveState: WaveState = WaveState.IDLE
        set(value) {
            field = value
            invalidate()
        }

    var audioLevel: Float = 0.0f
        set(value) {
            field = value.coerceIn(0f, 1f)
        }

    private var phase = 0f
    private var smoothLevel = 0.08f
    private val path = Path()
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val ticker = object : Runnable {
        override fun run() {
            val target = when (waveState) {
                WaveState.IDLE -> 0.08f
                WaveState.LISTENING -> 0.22f + audioLevel * 0.78f
                WaveState.THINKING -> 0.42f
                WaveState.SPEAKING -> 0.55f + 0.25f * sin(phase * 2.2f)
            }
            smoothLevel += (target - smoothLevel) * 0.22f
            phase += when (waveState) {
                WaveState.IDLE -> 0.05f
                WaveState.LISTENING -> 0.14f
                WaveState.THINKING -> 0.18f
                WaveState.SPEAKING -> 0.16f
            }
            invalidate()
            postDelayed(this, 16L)
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        post(ticker)
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(ticker)
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        val cy = h / 2f
        val maxAmp = h * 0.36f * smoothLevel

        val colors = when (waveState) {
            WaveState.THINKING -> intArrayOf(Color.parseColor("#818CF8"), Color.parseColor("#C084FC"), Color.parseColor("#38BDF8"))
            WaveState.SPEAKING -> intArrayOf(Color.parseColor("#22D3EE"), Color.parseColor("#818CF8"), Color.parseColor("#F472B6"))
            else -> intArrayOf(Color.parseColor("#38BDF8"), Color.parseColor("#818CF8"), Color.parseColor("#C084FC"))
        }

        for (ribbon in 0 until 3) {
            val amp = maxAmp * (1f - ribbon * 0.24f)
            val freq = 2.4f + ribbon * 0.75f
            val pOff = phase * (1f + ribbon * 0.28f) + ribbon * 1.4f
            paint.strokeWidth = (5.5f - ribbon * 1.3f)
            paint.shader = LinearGradient(0f, cy, w, cy, colors, null, Shader.TileMode.CLAMP)
            paint.alpha = (235 - ribbon * 55).coerceIn(60, 255)

            path.reset()
            val steps = 48
            for (i in 0..steps) {
                val u = i.toFloat() / steps
                val x = u * w
                // Hanning envelope tapers wave smoothly at left/right edges
                val env = sin(u * PI).toFloat().let { it * it }
                val y = cy + sin((u * freq * 2.0 * PI + pOff).toDouble()).toFloat() * amp * env
                if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            canvas.drawPath(path, paint)
        }
    }
}
