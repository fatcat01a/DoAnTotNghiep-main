package com.binh.maskdetector

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

data class MaskPrediction(
    val classKey: String,
    val labelVi: String,
    val confidence: Float,
    val color: Int,
    val isViolation: Boolean,
)

class MaskClassifier(context: Context) {

    private val inputSize = 224
    private val classes = arrayOf("with_mask", "mask_weared_incorrect", "without_mask")
    private val interpreter: Interpreter
    private val inputBuffer: ByteBuffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3).apply {
        order(ByteOrder.nativeOrder())
    }
    private val pixels = IntArray(inputSize * inputSize)

    init {
        val model = loadModelFile(context, "mask_detector_3class.tflite")
        val options = Interpreter.Options().apply { setNumThreads(4) }
        interpreter = Interpreter(model, options)
    }

    private fun loadModelFile(context: Context, assetName: String): MappedByteBuffer {
        context.assets.openFd(assetName).use { fd ->
            FileInputStream(fd.fileDescriptor).use { fis ->
                val channel = fis.channel
                return channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        }
    }

    @Synchronized
    fun classify(faceBitmap: Bitmap): MaskPrediction {
        val scaled = if (faceBitmap.width == inputSize && faceBitmap.height == inputSize) {
            faceBitmap
        } else {
            Bitmap.createScaledBitmap(faceBitmap, inputSize, inputSize, true)
        }

        scaled.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        inputBuffer.rewind()

        // Tiền xử lý giống mobilenet_v2.preprocess_input: (RGB / 127.5) - 1.0
        for (px in pixels) {
            val r = ((px shr 16) and 0xFF) / 127.5f - 1.0f
            val g = ((px shr 8) and 0xFF) / 127.5f - 1.0f
            val b = (px and 0xFF) / 127.5f - 1.0f
            inputBuffer.putFloat(r)
            inputBuffer.putFloat(g)
            inputBuffer.putFloat(b)
        }

        val output = Array(1) { FloatArray(3) }
        interpreter.run(inputBuffer, output)

        val probs = output[0]
        var bestIdx = 0
        for (i in 1 until probs.size) {
            if (probs[i] > probs[bestIdx]) bestIdx = i
        }
        val key = classes[bestIdx]
        val conf = probs[bestIdx]

        return when (key) {
            "with_mask" -> MaskPrediction(key, "Đeo đúng", conf, Color.rgb(21, 163, 74), false)
            "mask_weared_incorrect" -> MaskPrediction(key, "Đeo sai cách", conf, Color.rgb(217, 119, 6), true)
            else -> MaskPrediction(key, "Không đeo", conf, Color.rgb(220, 38, 38), true)
        }
    }

    fun close() {
        interpreter.close()
    }
}
