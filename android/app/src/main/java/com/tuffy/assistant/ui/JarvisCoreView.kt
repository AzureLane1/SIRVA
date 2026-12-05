package com.tuffy.assistant.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/**
 * 60 FPS Holographic J.A.R.V.I.S. Arc-Reactor Core visualizer for Tuffy Android!
 * Counter-rotating cyan HUD rings + glowing triangular reactor core pulsing live with voice.
 */
class JarvisCoreView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var waveState: WaveState = WaveState.IDLE
    var audioLevel: Float = 0f
        set(value) { field = value.coerceIn(0f, 1f) }

    private var angleOuter = 0f
    private var angleMid = 0f
    private var angleInner = 0f
    private var smoothLevel = 0.14f
    private var pulse = 0f

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }
    private val arcRect = RectF()
    private val triPath = Path()

    private val ticker = object : Runnable {
        override fun run() {
            if (visibility == VISIBLE) {
                val speed = when (waveState) {
                    WaveState.IDLE -> 0.8f
                    WaveState.LISTENING -> 2.1f
                    WaveState.THINKING -> 3.2f
                    WaveState.SPEAKING -> 2.4f
                }
                angleOuter = (angleOuter + 0.7f * speed) % 360f
                angleMid = (angleMid - 1.3f * speed) % 360f
                angleInner = (angleInner + 2.0f * speed) % 360f
                pulse = (pulse + 0.08f * speed) % (2f * PI.toFloat())
                val target = when (waveState) {
                    WaveState.IDLE -> 0.15f + 0.05f * sin(pulse)
                    WaveState.LISTENING -> 0.25f + audioLevel * 0.75f
                    WaveState.THINKING -> 0.55f + 0.2f * sin(pulse * 2f)
                    WaveState.SPEAKING -> 0.5f + 0.28f * kotlin.math.abs(sin(pulse * 2.2f))
                }
                smoothLevel += (target - smoothLevel) * 0.22f
                invalidate()
            }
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
        val cx = w / 2f
        val cy = h / 2f
        val maxR = min(w, h) / 2f - 10f

        val cyan = Color.parseColor("#22D3EE")
        val ice = Color.parseColor("#BAE6FD")

        // 1. Holographic radial glow
        fillPaint.shader = RadialGradient(
            cx, cy, maxR,
            intArrayOf(Color.argb((90 + 70 * smoothLevel).toInt(), 34, 211, 238), Color.argb(18, 34, 211, 238), Color.TRANSPARENT),
            floatArrayOf(0f, 0.6f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawCircle(cx, cy, maxR, fillPaint)
        fillPaint.shader = null

        // 2. Outer segmented Stark ring
        strokePaint.color = cyan
        strokePaint.alpha = 185
        strokePaint.strokeWidth = 5f
        arcRect.set(cx - maxR, cy - maxR, cx + maxR, cy + maxR)
        for (i in 0 until 6) {
            canvas.drawArc(arcRect, angleOuter + i * 60f, 38f, false, strokePaint)
        }

        // 3. Counter-rotating mid ring
        val midR = maxR * 0.80f
        strokePaint.color = ice
        strokePaint.alpha = 210
        strokePaint.strokeWidth = 7f
        arcRect.set(cx - midR, cy - midR, cx + midR, cy + midR)
        for (i in 0 until 4) {
            canvas.drawArc(arcRect, angleMid + i * 90f, 56f, false, strokePaint)
        }

        // 4. Inner reactor coils
        val coilR = maxR * 0.64f
        strokePaint.color = Color.WHITE
        strokePaint.alpha = 220
        strokePaint.strokeWidth = 10f
        arcRect.set(cx - coilR, cy - coilR, cx + coilR, cy + coilR)
        for (i in 0 until 10) {
            canvas.drawArc(arcRect, angleInner + i * 36f, 18f, false, strokePaint)
        }

        // 5. Inverted triangular Arc-Reactor core
        val triR = maxR * 0.48f * (0.94f + 0.08f * smoothLevel)
        triPath.reset()
        val angles = floatArrayOf(90f, 210f, 330f)
        for (i in angles.indices) {
            val rad = Math.toRadians(angles[i].toDouble())
            val x = cx + (triR * cos(rad)).toFloat()
            val y = cy + (triR * sin(rad)).toFloat()
            if (i == 0) triPath.moveTo(x, y) else triPath.lineTo(x, y)
        }
        triPath.close()
        fillPaint.color = Color.argb((120 + 80 * smoothLevel).toInt(), 56, 224, 255)
        canvas.drawPath(triPath, fillPaint)
        strokePaint.color = ice
        strokePaint.strokeWidth = 4f
        canvas.drawPath(triPath, strokePaint)

        // 6. Core label
        textPaint.textSize = maxR * 0.17f
        val lbl = when (waveState) {
            WaveState.IDLE -> "J.A.R.V.I.S"
            WaveState.LISTENING -> "LISTEN"
            WaveState.THINKING -> "THINK"
            WaveState.SPEAKING -> "SPEAK"
        }
        canvas.drawText(lbl, cx, cy + textPaint.textSize * 0.25f, textPaint)
    }
}
