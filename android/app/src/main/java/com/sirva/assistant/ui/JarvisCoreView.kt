package com.sirva.assistant.ui

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.*

/**
 * Interactive 60 FPS 3D Golden J.A.R.V.I.S. Holographic Neural Matrix Sphere for SIRVA Android.
 *
 * - Slowly rotates in true 3D perspective when idle (accelerates when listening/thinking/speaking).
 * - Touch & drag directly on the sphere to spin/orbit it freely in 3D with smooth inertia!
 * - Single tap (drag < 18px) triggers voice capture via OnClickListener.
 */
class JarvisCoreView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    var waveState: WaveState = WaveState.IDLE
        set(value) {
            field = value
            invalidate()
        }

    var audioLevel: Float = 0.14f
        set(value) {
            field = value.coerceIn(0f, 1f)
        }

    private var rotX = 0.28f
    private var rotY = 0f
    private var rotZ = 0.14f
    private var ringPhase = 0f
    private var velX = 0f
    private var velY = 0f
    private var pulse = 0f
    private var smoothLevel = 0.14f

    private var dragging = false
    private var lastTouchX = 0f
    private var lastTouchY = 0f
    private var dragDistance = 0f

    private val nodes: Array<FloatArray>
    private val edges: List<Pair<Int, Int>>

    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#FFFBEB")
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    init {
        val n = 64
        val ga = (PI * (3.0 - sqrt(5.0))).toFloat()
        nodes = Array(n) { i ->
            val y = 1f - (i.toFloat() / (n - 1).toFloat()) * 2f
            val r = sqrt(max(0f, 1f - y * y))
            val th = ga * i
            floatArrayOf(cos(th) * r, y, sin(th) * r)
        }
        val edgeList = mutableListOf<Pair<Int, Int>>()
        for (i in 0 until n) {
            for (j in i + 1 until n) {
                val dx = nodes[i][0] - nodes[j][0]
                val dy = nodes[i][1] - nodes[j][1]
                val dz = nodes[i][2] - nodes[j][2]
                if (dx * dx + dy * dy + dz * dz < 0.34f) {
                    edgeList.add(i to j)
                }
            }
        }
        edges = edgeList
    }

    private val frameTick = object : Runnable {
        override fun run() {
            if (visibility == VISIBLE) {
                val speed = when (waveState) {
                    WaveState.IDLE -> 0.65f
                    WaveState.LISTENING -> 1.9f
                    WaveState.THINKING -> 2.6f
                    WaveState.SPEAKING -> 1.75f
                }
                if (!dragging) {
                    rotY = (rotY + 0.0085f * speed + velY) % (2f * PI.toFloat())
                    rotX = (rotX + velX).coerceIn(-1.35f, 1.35f)
                    rotZ = (rotZ + 0.0028f * speed) % (2f * PI.toFloat())
                    velX *= 0.91f
                    velY *= 0.91f
                }
                ringPhase = (ringPhase + 0.016f * speed) % (2f * PI.toFloat())
                pulse = (pulse + 0.065f * speed) % (2f * PI.toFloat())

                val target = when (waveState) {
                    WaveState.IDLE -> 0.16f + 0.06f * sin(pulse)
                    WaveState.LISTENING -> 0.32f + audioLevel * 0.68f
                    WaveState.THINKING -> 0.54f + 0.22f * sin(pulse * 2f)
                    WaveState.SPEAKING -> 0.45f + max(audioLevel * 0.55f, 0.24f * abs(sin(pulse * 2.3f)))
                }
                smoothLevel += (target - smoothLevel) * 0.22f
                invalidate()
            }
            postDelayed(this, 20L)
        }
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        removeCallbacks(frameTick)
        post(frameTick)
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(frameTick)
        super.onDetachedFromWindow()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                dragging = true
                lastTouchX = event.x
                lastTouchY = event.y
                dragDistance = 0f
                velX = 0f
                velY = 0f
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (dragging) {
                    val dx = event.x - lastTouchX
                    val dy = event.y - lastTouchY
                    dragDistance += hypot(dx.toDouble(), dy.toDouble()).toFloat()
                    rotY += dx * 0.012f
                    rotX = (rotX + dy * 0.012f).coerceIn(-1.35f, 1.35f)
                    velY = dx * 0.0045f
                    velX = dy * 0.0045f
                    lastTouchX = event.x
                    lastTouchY = event.y
                    invalidate()
                    return true
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                dragging = false
                parent?.requestDisallowInterceptTouchEvent(false)
                if (event.actionMasked == MotionEvent.ACTION_UP && dragDistance < 18f) {
                    performClick()
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    private fun rotate3D(x: Float, y: Float, z: Float, rx: Float, ry: Float, rz: Float, out: FloatArray) {
        val cy = cos(ry); val sy = sin(ry)
        val x1 = x * cy + z * sy
        val z1 = -x * sy + z * cy
        val cx = cos(rx); val sx = sin(rx)
        val y2 = y * cx - z1 * sx
        val z2 = y * sx + z1 * cx
        val cz = cos(rz); val sz = sin(rz)
        out[0] = x1 * cz - y2 * sz
        out[1] = x1 * sz + y2 * cz
        out[2] = z2
    }

    private fun draw3DRing(
        canvas: Canvas,
        cx: Float,
        cy: Float,
        radius: Float,
        tiltX: Float,
        tiltY: Float,
        spin: Float,
        segments: Int,
        arcRatio: Float,
        baseColor: Int,
        strokeWidth: Float
    ) {
        val steps = 8
        val segAngle = (2f * PI.toFloat()) / segments
        val tmp = FloatArray(3)
        val p1 = FloatArray(3)
        for (seg in 0 until segments) {
            val startA = spin + seg * segAngle
            val spanA = segAngle * arcRatio
            var prevX = 0f; var prevY = 0f; var hasPrev = false
            for (k in 0..steps) {
                val a = startA + (spanA * k) / steps
                rotate3D(cos(a), sin(a), 0f, tiltX, tiltY, 0f, tmp)
                rotate3D(tmp[0], tmp[1], tmp[2], rotX, rotY, rotZ, p1)
                val sc = 3.2f / max(0.8f, 3.2f - p1[2])
                val sx = cx + p1[0] * radius * sc
                val sy = cy + p1[1] * radius * sc
                if (hasPrev) {
                    val depth = ((p1[2] + 1.15f) / 2.3f).coerceIn(0f, 1f)
                    linePaint.color = Color.argb(
                        (48 + 195 * depth).toInt(),
                        Color.red(baseColor),
                        Color.green(baseColor),
                        Color.blue(baseColor)
                    )
                    linePaint.strokeWidth = strokeWidth * (0.65f + 0.55f * depth)
                    canvas.drawLine(prevX, prevY, sx, sy, linePaint)
                }
                prevX = sx; prevY = sy; hasPrev = true
            }
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 8f || h <= 8f) return
        val cx = w / 2f
        val cy = h / 2f
        val baseR = min(w, h) * 0.34f

        val isCalled = waveState != WaveState.IDLE
        val primary = if (isCalled) Color.parseColor("#38BDF8") else Color.parseColor("#FFB81C")
        val bright = when (waveState) {
            WaveState.IDLE -> Color.parseColor("#FFE580")
            WaveState.LISTENING -> Color.parseColor("#00E5FF")
            WaveState.THINKING -> Color.parseColor("#7DD3FC")
            WaveState.SPEAKING -> Color.parseColor("#38BDF8")
        }

        // 1. Volumetric golden aura
        val auraR = baseR * (1.35f + 0.14f * smoothLevel)
        fillPaint.shader = RadialGradient(
            cx, cy, auraR,
            intArrayOf(
                Color.argb((85 + 95 * smoothLevel).toInt(), Color.red(bright), Color.green(bright), Color.blue(bright)),
                Color.argb(42, Color.red(primary), Color.green(primary), Color.blue(primary)),
                Color.TRANSPARENT
            ),
            floatArrayOf(0f, 0.45f, 1f),
            Shader.TileMode.CLAMP
        )
        canvas.drawCircle(cx, cy, auraR, fillPaint)
        fillPaint.shader = null

        // 2. 3D tilted golden orbital rings
        draw3DRing(canvas, cx, cy, baseR * 1.18f, 0.38f, 0.22f, ringPhase, 6, 0.72f, primary, 7f)
        draw3DRing(canvas, cx, cy, baseR * 1.05f, -0.52f, 0.45f, -ringPhase * 1.35f, 8, 0.58f, bright, 3.8f)
        draw3DRing(canvas, cx, cy, baseR * 0.90f, 1.05f, -0.35f, ringPhase * 1.85f, 10, 0.48f, primary, 2.8f)

        // 3. Project 3D Fibonacci neural nodes
        val pulseR = baseR * 0.72f * (1f + 0.08f * smoothLevel)
        val projX = FloatArray(nodes.size)
        val projY = FloatArray(nodes.size)
        val projZ = FloatArray(nodes.size)
        val tmp = FloatArray(3)
        for (i in nodes.indices) {
            rotate3D(nodes[i][0], nodes[i][1], nodes[i][2], rotX, rotY, rotZ, tmp)
            val sc = 3.2f / max(0.8f, 3.2f - tmp[2])
            projX[i] = cx + tmp[0] * pulseR * sc
            projY[i] = cy + tmp[1] * pulseR * sc
            projZ[i] = tmp[2]
        }

        // 4. 3D Synaptic filament web
        for ((i, j) in edges) {
            val depth = ((0.5f * (projZ[i] + projZ[j]) + 1f) * 0.5f).coerceIn(0f, 1f)
            val c = if (depth > 0.62f) bright else primary
            linePaint.color = Color.argb((26 + 135 * depth).toInt(), Color.red(c), Color.green(c), Color.blue(c))
            linePaint.strokeWidth = 1.2f + 1.8f * depth
            canvas.drawLine(projX[i], projY[i], projX[j], projY[j], linePaint)
        }

        // 5. Depth-sorted glowing nodes
        val order = nodes.indices.sortedBy { projZ[it] }
        for (idx in order) {
            val depth = ((projZ[idx] + 1f) * 0.5f).coerceIn(0f, 1f)
            val c = if (depth > 0.58f) bright else primary
            fillPaint.color = Color.argb((75 + 180 * depth).toInt(), Color.red(c), Color.green(c), Color.blue(c))
            val nr = (2.4f + 3.8f * depth) * (0.9f + 0.25f * smoothLevel)
            canvas.drawCircle(projX[idx], projY[idx], nr, fillPaint)
        }

        // 6. Dark backing disc + crisp SIRVA center label
        fillPaint.color = if (isCalled) Color.argb(178, 4, 16, 32) else Color.argb(168, 12, 8, 2)
        canvas.drawOval(cx - baseR * 0.42f, cy - baseR * 0.24f, cx + baseR * 0.42f, cy + baseR * 0.24f, fillPaint)

        textPaint.color = Color.parseColor(if (isCalled) "#F0F9FF" else "#FFFBEB")
        textPaint.textSize = baseR * 0.24f
        val lbl = when (waveState) {
            WaveState.IDLE -> "SIRVA"
            WaveState.LISTENING -> "LISTEN"
            WaveState.THINKING -> "THINK"
            WaveState.SPEAKING -> "SPEAK"
        }
        canvas.drawText(lbl, cx, cy + textPaint.textSize * 0.34f, textPaint)
    }
}
