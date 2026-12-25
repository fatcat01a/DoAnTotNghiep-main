package com.binh.maskdetector

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View

data class DetectedBox(
    val rect: RectF,
    val prediction: MaskPrediction,
)

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val boxes = mutableListOf<DetectedBox>()
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 36f
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }

    fun setResults(newBoxes: List<DetectedBox>) {
        boxes.clear()
        boxes.addAll(newBoxes)
        postInvalidate()
    }

    fun clear() {
        boxes.clear()
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        for (item in boxes) {
            val r = item.rect
            val pred = item.prediction
            boxPaint.color = pred.color
            bgPaint.color = pred.color

            canvas.drawRoundRect(r, 14f, 14f, boxPaint)

            val label = "${pred.labelVi}: ${(pred.confidence * 100f).toInt()}%"
            val tw = textPaint.measureText(label)
            val th = textPaint.fontMetrics.let { it.descent - it.ascent }
            val padX = 16f
            val padY = 10f

            val left = r.left.coerceIn(0f, (width - tw - 2 * padX).coerceAtLeast(0f))
            var bottom = r.top - 8f
            var top = bottom - th - 2 * padY
            if (top < 0f) {
                top = r.top + 8f
                bottom = top + th + 2 * padY
            }
            val badgeRect = RectF(left, top, left + tw + 2 * padX, bottom)
            canvas.drawRoundRect(badgeRect, 10f, 10f, bgPaint)

            val baseline = top + padY - textPaint.fontMetrics.ascent
            canvas.drawText(label, left + padX, baseline, textPaint)
        }
    }
}
