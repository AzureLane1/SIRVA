package com.sirva.assistant.ui

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import com.sirva.assistant.tools.RichCardData

/**
 * Renders native in-app visual cards (News, Weather, Knowledge, Metric, System/Battery Terminal)
 * matching Sirva's dark neon glass card theme.
 */
object RichCardRenderer {

    fun buildCardView(context: Context, card: RichCardData): View {
        val dp = context.resources.displayMetrics.density
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            val pad = (14 * dp).toInt()
            setPadding(pad, pad, pad, pad)
            background = GradientDrawable().apply {
                cornerRadius = 18 * dp
                setColor(Color.parseColor("#141B2D"))
                setStroke((1 * dp).toInt(), Color.parseColor("#334155"))
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = (8 * dp).toInt()
                bottomMargin = (8 * dp).toInt()
            }
        }

        val titleView = TextView(context).apply {
            text = card.title
            setTextColor(Color.parseColor("#F8FAFC"))
            textSize = 15f
            setTypeface(null, Typeface.BOLD)
        }
        container.addView(titleView)

        if (card.subtitle.isNotBlank()) {
            val subView = TextView(context).apply {
                text = card.subtitle
                setTextColor(Color.parseColor("#94A3B8"))
                textSize = 12f
                setPadding(0, (2 * dp).toInt(), 0, (4 * dp).toInt())
            }
            container.addView(subView)
        }

        if (card.value.isNotBlank()) {
            val valView = TextView(context).apply {
                text = card.value
                setTextColor(Color.parseColor("#38BDF8"))
                textSize = 26f
                setTypeface(null, Typeface.BOLD)
                setPadding(0, (4 * dp).toInt(), 0, (4 * dp).toInt())
            }
            container.addView(valView)
        }

        if (card.body.isNotBlank()) {
            val bodyView = TextView(context).apply {
                text = card.body
                setTextColor(Color.parseColor("#CBD5E1"))
                textSize = 13.5f
                setPadding(0, (4 * dp).toInt(), 0, (2 * dp).toInt())
            }
            container.addView(bodyView)
        }

        for ((k, v) in card.items) {
            val row = LinearLayout(context).apply {
                orientation = if (card.kind == "news") LinearLayout.VERTICAL else LinearLayout.HORIZONTAL
                setPadding(0, (5 * dp).toInt(), 0, (5 * dp).toInt())
            }
            val keyView = TextView(context).apply {
                text = if (card.kind == "news") "• $k" else k
                setTextColor(Color.parseColor("#E2E8F0"))
                textSize = 13f
                if (card.kind != "news") {
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                }
            }
            val valView = TextView(context).apply {
                text = v
                setTextColor(Color.parseColor("#818CF8"))
                textSize = 12f
                if (card.kind == "terminal") setTypeface(Typeface.MONOSPACE, Typeface.BOLD)
            }
            row.addView(keyView)
            row.addView(valView)
            container.addView(row)
        }

        return container
    }
}
