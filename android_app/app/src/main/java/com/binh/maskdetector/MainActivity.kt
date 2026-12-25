package com.binh.maskdetector

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.RectF
import android.media.AudioManager
import android.media.ToneGenerator
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.binh.maskdetector.databinding.ActivityMainBinding
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors
import kotlin.math.max

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var classifier: MaskClassifier
    private lateinit var faceDetector: FaceDetector
    private val cameraExecutor = Executors.newSingleThreadExecutor()

    private var lensFacing = CameraSelector.LENS_FACING_FRONT
    private var isStaticMode = false
    private var soundEnabled = true
    private var lastBeepTime = 0L
    private var lastFrameTime = 0L
    private var smoothFps = 0f
    private var toneGen: ToneGenerator? = null

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            binding.tvStatusHint.text = "Cần quyền Camera để nhận diện trực tiếp."
            Toast.makeText(this, "Vui lòng cấp quyền Camera trong Cài đặt.", Toast.LENGTH_LONG).show()
        }
    }

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        if (uri != null) {
            processStaticImage(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        classifier = MaskClassifier(this)
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.12f)
            .build()
        faceDetector = FaceDetection.getClient(options)

        try {
            toneGen = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 70)
        } catch (_: Exception) {
            toneGen = null
        }

        binding.btnSwitchCam.setOnClickListener {
            if (isStaticMode) {
                isStaticMode = false
                binding.ivStaticImage.visibility = View.GONE
                binding.previewView.visibility = View.VISIBLE
                binding.overlayView.clear()
                binding.tvStatusHint.text = "Chế độ camera trực tiếp"
                binding.btnSwitchCam.text = "Đổi cam"
            } else {
                lensFacing = if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                    CameraSelector.LENS_FACING_BACK
                } else {
                    CameraSelector.LENS_FACING_FRONT
                }
                startCamera()
            }
        }

        binding.btnPickImage.setOnClickListener {
            pickImageLauncher.launch("image/*")
        }

        binding.btnToggleSound.setOnClickListener {
            soundEnabled = !soundEnabled
            binding.btnToggleSound.text = if (soundEnabled) "Âm: Bật" else "Âm: Tắt"
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.previewView.surfaceProvider)
            }

            val analyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { proxy ->
                        analyzeFrame(proxy)
                    }
                }

            val selector = CameraSelector.Builder()
                .requireLensFacing(lensFacing)
                .build()

            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, selector, preview, analyzer)
                val camLabel = if (lensFacing == CameraSelector.LENS_FACING_FRONT) "Camera trước" else "Camera sau"
                binding.tvStatusHint.text = "$camLabel • 3 lớp"
            } catch (exc: Exception) {
                binding.tvStatusHint.text = "Không mở được camera: ${exc.localizedMessage}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeFrame(imageProxy: ImageProxy) {
        if (isStaticMode) {
            imageProxy.close()
            return
        }

        val rotation = imageProxy.imageInfo.rotationDegrees
        val rawBitmap = imageProxy.toBitmap()
        imageProxy.close()

        val rotated = rotateBitmap(rawBitmap, rotation, lensFacing == CameraSelector.LENS_FACING_FRONT)
        val inputImage = InputImage.fromBitmap(rotated, 0)

        faceDetector.process(inputImage)
            .addOnSuccessListener { faces ->
                if (isStaticMode) return@addOnSuccessListener
                val viewW = binding.overlayView.width.toFloat()
                val viewH = binding.overlayView.height.toFloat()
                if (viewW <= 0f || viewH <= 0f) return@addOnSuccessListener

                val scale = max(viewW / rotated.width.toFloat(), viewH / rotated.height.toFloat())
                val offsetX = (viewW - rotated.width * scale) / 2f
                val offsetY = (viewH - rotated.height * scale) / 2f

                val detected = mutableListOf<DetectedBox>()
                var cOk = 0
                var cInc = 0
                var cNo = 0
                var hasViolation = false

                for (face in faces) {
                    val crop = cropFace(rotated, face.boundingBox) ?: continue
                    val pred = classifier.classify(crop)
                    when (pred.classKey) {
                        "with_mask" -> cOk++
                        "mask_weared_incorrect" -> {
                            cInc++
                            hasViolation = true
                        }
                        else -> {
                            cNo++
                            hasViolation = true
                        }
                    }

                    val bb = face.boundingBox
                    val mapped = RectF(
                        bb.left * scale + offsetX,
                        bb.top * scale + offsetY,
                        bb.right * scale + offsetX,
                        bb.bottom * scale + offsetY
                    )
                    detected.add(DetectedBox(mapped, pred))
                }

                val now = SystemClock.elapsedRealtime()
                if (lastFrameTime > 0L) {
                    val fps = 1000f / max(1L, now - lastFrameTime).toFloat()
                    smoothFps = if (smoothFps == 0f) fps else (0.8f * smoothFps + 0.2f * fps)
                }
                lastFrameTime = now

                if (hasViolation && soundEnabled && now - lastBeepTime >= 2500L) {
                    lastBeepTime = now
                    toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 150)
                }

                runOnUiThread {
                    binding.overlayView.setResults(detected)
                    binding.tvCountOk.text = "Đúng: $cOk"
                    binding.tvCountInc.text = "Sai: $cInc"
                    binding.tvCountNo.text = "Không đeo: $cNo"
                    binding.tvFps.text = if (smoothFps > 0f) "FPS %.1f".format(smoothFps) else "FPS --"
                }
            }
            .addOnFailureListener {
                // Bỏ qua khung hình lỗi
            }
    }

    private fun processStaticImage(uri: Uri) {
        val bitmap = try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val src = ImageDecoder.createSource(contentResolver, uri)
                ImageDecoder.decodeBitmap(src) { decoder, _, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                }
            } else {
                contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
            }
        } catch (exc: Exception) {
            Toast.makeText(this, "Không đọc được ảnh: ${exc.localizedMessage}", Toast.LENGTH_SHORT).show()
            return
        } ?: return

        isStaticMode = true
        binding.previewView.visibility = View.GONE
        binding.ivStaticImage.visibility = View.VISIBLE
        binding.ivStaticImage.setImageBitmap(bitmap)
        binding.overlayView.clear()
        binding.btnSwitchCam.text = "Về camera"
        binding.tvStatusHint.text = "Ảnh tĩnh • Đang phân tích..."

        val inputImage = InputImage.fromBitmap(bitmap, 0)
        faceDetector.process(inputImage)
            .addOnSuccessListener { faces ->
                val viewW = binding.overlayView.width.toFloat()
                val viewH = binding.overlayView.height.toFloat()
                val scale = minOf(viewW / bitmap.width.toFloat(), viewH / bitmap.height.toFloat())
                val offsetX = (viewW - bitmap.width * scale) / 2f
                val offsetY = (viewH - bitmap.height * scale) / 2f

                val detected = mutableListOf<DetectedBox>()
                var cOk = 0
                var cInc = 0
                var cNo = 0
                for (face in faces) {
                    val crop = cropFace(bitmap, face.boundingBox) ?: continue
                    val pred = classifier.classify(crop)
                    when (pred.classKey) {
                        "with_mask" -> cOk++
                        "mask_weared_incorrect" -> cInc++
                        else -> cNo++
                    }
                    val bb = face.boundingBox
                    val mapped = RectF(
                        bb.left * scale + offsetX,
                        bb.top * scale + offsetY,
                        bb.right * scale + offsetX,
                        bb.bottom * scale + offsetY
                    )
                    detected.add(DetectedBox(mapped, pred))
                }
                binding.overlayView.setResults(detected)
                binding.tvCountOk.text = "Đúng: $cOk"
                binding.tvCountInc.text = "Sai: $cInc"
                binding.tvCountNo.text = "Không đeo: $cNo"
                binding.tvStatusHint.text = "Ảnh tĩnh • Phát hiện ${detected.size} khuôn mặt"
            }
            .addOnFailureListener {
                binding.tvStatusHint.text = "Lỗi phân tích ảnh."
            }
    }

    private fun cropFace(src: Bitmap, box: Rect): Bitmap? {
        val left = box.left.coerceIn(0, src.width - 1)
        val top = box.top.coerceIn(0, src.height - 1)
        val right = box.right.coerceIn(left + 1, src.width)
        val bottom = box.bottom.coerceIn(top + 1, src.height)
        val w = right - left
        val h = bottom - top
        if (w < 20 || h < 20) return null
        return Bitmap.createBitmap(src, left, top, w, h)
    }

    private fun rotateBitmap(src: Bitmap, degrees: Int, mirror: Boolean): Bitmap {
        val matrix = Matrix().apply {
            if (degrees != 0) postRotate(degrees.toFloat())
            if (mirror) postScale(-1f, 1f)
        }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        classifier.close()
        faceDetector.close()
        toneGen?.release()
    }
}
