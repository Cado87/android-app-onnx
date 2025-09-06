package com.example.test3

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.YuvImage
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview as CameraXPreview // Renamed to avoid clash
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.example.test3.ui.theme.Test3Theme
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.util.Collections
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Color
import android.graphics.Typeface
import android.view.View
import android.graphics.RectF as AndroidRectF

// Custom overlay view to draw bounding boxes
class DetectionOverlayView(context: android.content.Context) : View(context) {
    private val paint = Paint().apply {
        isAntiAlias = true
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    
    private val textPaint = Paint().apply {
        isAntiAlias = true
        color = Color.WHITE
        textSize = 32f
        typeface = Typeface.DEFAULT_BOLD
    }
    
    private val backgroundPaint = Paint().apply {
        color = Color.BLACK
        alpha = 128
    }
    
    private var detections: List<Detection> = emptyList()
    private var previewWidth: Int = 0
    private var previewHeight: Int = 0
    
    fun updateDetections(detections: List<Detection>, previewWidth: Int, previewHeight: Int) {
        this.detections = detections
        this.previewWidth = previewWidth
        this.previewHeight = previewHeight
        postInvalidate() // Trigger redraw
    }
    
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        
        if (previewWidth == 0 || previewHeight == 0) return
        
        val scaleX = width.toFloat() / previewWidth
        val scaleY = height.toFloat() / previewHeight
        
        for (detection in detections) {
            // Scale bounding box to overlay size
            val scaledLeft = detection.boundingBox.left * scaleX
            val scaledTop = detection.boundingBox.top * scaleY
            val scaledRight = detection.boundingBox.right * scaleX
            val scaledBottom = detection.boundingBox.bottom * scaleY
            
            val rect = AndroidRectF(scaledLeft, scaledTop, scaledRight, scaledBottom)
            
            // Draw bounding box with different colors for different classes
            paint.color = getColorForClass(detection.className)
            canvas.drawRect(rect, paint)
            
            // Draw label background
            val label = "${detection.className} (${String.format("%.2f", detection.confidence)})"
            val textWidth = textPaint.measureText(label)
            val textHeight = textPaint.textSize
            
            val labelRect = AndroidRectF(
                scaledLeft,
                scaledTop - textHeight - 8,
                scaledLeft + textWidth + 16,
                scaledTop
            )
            canvas.drawRect(labelRect, backgroundPaint)
            
            // Draw label text
            canvas.drawText(
                label,
                scaledLeft + 8,
                scaledTop - 8,
                textPaint
            )
        }
    }
    
    private fun getColorForClass(className: String): Int {
        return when (className.lowercase()) {
            "person" -> Color.RED
            "bicycle" -> Color.BLUE
            "car" -> Color.GREEN
            "motorcycle" -> Color.YELLOW
            "truck" -> Color.CYAN
            "bus" -> Color.MAGENTA
            else -> Color.WHITE
        }
    }
}

// Non-Maximum Suppression function
private fun applyNMS(detections: List<Detection>, iouThreshold: Float): List<Detection> {
    if (detections.isEmpty()) return emptyList()
    
    // Sort detections by confidence score (highest first)
    val sortedDetections = detections.sortedByDescending { it.confidence }
    val selectedDetections = mutableListOf<Detection>()
    
    for (detection in sortedDetections) {
        var shouldAdd = true
        
        // Check if this detection overlaps significantly with any already selected detection
        for (selected in selectedDetections) {
            if (calculateIoU(detection.boundingBox, selected.boundingBox) > iouThreshold) {
                shouldAdd = false
                break
            }
        }
        
        if (shouldAdd) {
            selectedDetections.add(detection)
        }
    }
    
    return selectedDetections
}

// Calculate Intersection over Union (IoU) between two rectangles
private fun calculateIoU(rect1: RectF, rect2: RectF): Float {
    val intersectionLeft = maxOf(rect1.left, rect2.left)
    val intersectionTop = maxOf(rect1.top, rect2.top)
    val intersectionRight = minOf(rect1.right, rect2.right)
    val intersectionBottom = minOf(rect1.bottom, rect2.bottom)
    
    if (intersectionLeft >= intersectionRight || intersectionTop >= intersectionBottom) {
        return 0f
    }
    
    val intersectionArea = (intersectionRight - intersectionLeft) * (intersectionBottom - intersectionTop)
    val rect1Area = (rect1.right - rect1.left) * (rect1.bottom - rect1.top)
    val rect2Area = (rect2.right - rect2.left) * (rect2.bottom - rect2.top)
    val unionArea = rect1Area + rect2Area - intersectionArea
    
    return if (unionArea > 0) intersectionArea / unionArea else 0f
}

class MainActivity : ComponentActivity() {
    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var isModelLoadedState by mutableStateOf(false)
    private lateinit var cameraExecutor: ExecutorService
    private var previewView: PreviewView? = null // To hold the reference to PreviewView
    private var overlayView: DetectionOverlayView? = null // To hold the reference to overlay view

    private val requestPermissionLauncher: ActivityResultLauncher<String> =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted: Boolean ->
            if (isGranted) {
                Toast.makeText(this, "Permission Granted", Toast.LENGTH_SHORT).show()
                previewView?.let { pv -> startCamera(pv) }
            } else {
                Toast.makeText(this, "Permission Denied", Toast.LENGTH_SHORT).show()
            }
        }

    companion object {
        private const val TAG = "MainActivity" // For logging
        private const val MODEL_WIDTH = 640
        private const val MODEL_HEIGHT = 640
        private const val INPUT_NAME = "images"
        private const val OUTPUT_NAME = "output0" // From Netron
        private const val CONFIDENCE_THRESHOLD = 0.5f // Adjust as needed
        private const val IOU_THRESHOLD = 0.45f // For non-maximum suppression
        // TODO: Replace with your actual class names in the correct order
        private val CLASS_NAMES = listOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
            "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
            "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
            "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
            "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        ortEnv = OrtEnvironment.getEnvironment()
        loadModel()

        cameraExecutor = Executors.newSingleThreadExecutor()

        setContent {
            Test3Theme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    Box(modifier = Modifier.fillMaxSize()) {
                        // Camera Preview
                        AndroidView(
                            factory = { context ->
                                PreviewView(context).apply {
                                    this@MainActivity.previewView = this
                                    layoutParams = android.view.ViewGroup.LayoutParams(
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT
                                    )
                                    // If permission already granted when view is created, start camera
                                    if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                                        startCamera(this)
                                    }
                                }
                            },
                            modifier = Modifier.fillMaxSize()
                        )
                        
                        // Detection Overlay
                        AndroidView(
                            factory = { context ->
                                DetectionOverlayView(context).apply {
                                    this@MainActivity.overlayView = this
                                    layoutParams = android.view.ViewGroup.LayoutParams(
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT
                                    )
                                }
                            },
                            modifier = Modifier.fillMaxSize()
                        )
                        
                        Greeting(
                            name = "Android",
                            isModelLoaded = isModelLoadedState,
                            modifier = Modifier.padding(innerPadding)
                        )
                    }
                }
            }
        }
        requestCameraPermission()
    }

    private fun loadModel() {
        try {
            val modelPath = "yolo11n.onnx" // Make sure this is in assets folder
            val modelBytes = assets.open(modelPath).readBytes()
            session = ortEnv?.createSession(modelBytes, OrtSession.SessionOptions())
            isModelLoadedState = true
            Log.d(TAG, "Model loaded successfully from $modelPath")
            session?.inputNames?.let { Log.d(TAG, "Model Input Names: $it") }
            session?.outputNames?.let { Log.d(TAG, "Model Output Names: $it") }
            session?.inputInfo?.forEach { (name, info) -> Log.d(TAG, "Input Info - Name: $name, Info: $info") }
            session?.outputInfo?.forEach { (name, info) -> Log.d(TAG, "Output Info - Name: $name, Info: $info") }


        } catch (e: Exception) {
            Log.e(TAG, "Error loading model: ${e.localizedMessage}", e)
            Toast.makeText(this, "Error loading model: ${e.localizedMessage}", Toast.LENGTH_LONG).show()
            isModelLoadedState = false
        }
    }

    private fun requestCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED -> {
                Toast.makeText(this, "Camera permission already granted.", Toast.LENGTH_SHORT).show()
                // Ensure previewView is initialized before starting camera
                previewView?.let { if (it.display != null) startCamera(it) }
            }
            shouldShowRequestPermissionRationale(Manifest.permission.CAMERA) -> {
                Toast.makeText(this, "Camera permission is needed to display the camera preview.", Toast.LENGTH_LONG).show()
                requestPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
            else -> {
                requestPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
        }
    }

    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap? {
        if (imageProxy.format == ImageFormat.YUV_420_888 || imageProxy.format == ImageFormat.YUV_422_888 || imageProxy.format == ImageFormat.YUV_444_888) {
            val yBuffer = imageProxy.planes[0].buffer // Y
            val uBuffer = imageProxy.planes[1].buffer // U
            val vBuffer = imageProxy.planes[2].buffer // V

            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()

            val nv21 = ByteArray(ySize + uSize + vSize)

            yBuffer.get(nv21, 0, ySize)
            vBuffer.get(nv21, ySize, vSize) // NV21 format requires V before U
            uBuffer.get(nv21, ySize + vSize, uSize)

            val yuvImage = YuvImage(nv21, ImageFormat.NV21, imageProxy.width, imageProxy.height, null)
            val out = ByteArrayOutputStream()
            yuvImage.compressToJpeg(Rect(0, 0, yuvImage.width, yuvImage.height), 100, out) // TODO: Check quality impact
            val imageBytes = out.toByteArray()
            return BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        } else if (imageProxy.format == ImageFormat.JPEG) {
            val buffer = imageProxy.planes[0].buffer
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)
            return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        }
        Log.e(TAG, "Unsupported image format: ${imageProxy.format}")
        return null
    }


    private fun startCamera(pv: PreviewView) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            try {
                val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()
                val cameraPreview = CameraXPreview.Builder()
                    .build()
                    .also {
                        it.setSurfaceProvider(pv.surfaceProvider)
                    }

                val imageAnalysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                    .also {
                        it.setAnalyzer(cameraExecutor, ImageAnalysis.Analyzer { imageProxy ->
                            Log.d(TAG, "New frame received. ortEnv: ${ortEnv != null}, session: ${session != null}, modelLoaded: $isModelLoadedState, previewView: ${previewView != null}")

                            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
                            val originalBitmap = imageProxyToBitmap(imageProxy)

                            if (originalBitmap == null) {
                                Log.e(TAG, "Bitmap is null, cannot proceed with inference.")
                                imageProxy.close()
                                return@Analyzer
                            }
                            Log.d(TAG, "Bitmap created: ${originalBitmap.width}x${originalBitmap.height}, Rotation: $rotationDegrees degrees")

                            var currentBitmap = originalBitmap // Start with the original bitmap

                            if (session != null && ortEnv != null && isModelLoadedState) {
                                Log.d(TAG, "Conditions met for inference. Attempting to create input tensor.")
                                var inputTensor: OnnxTensor? = null
                                try {
                                    // Rotate bitmap
                                    val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
                                    val rotatedBitmap = Bitmap.createBitmap(currentBitmap, 0, 0, currentBitmap.width, currentBitmap.height, matrix, true)
                                    if (currentBitmap !== rotatedBitmap) { // Only recycle if a new bitmap was created
                                        currentBitmap.recycle()
                                    }
                                    currentBitmap = rotatedBitmap
                                    Log.d(TAG, "Bitmap rotated.")

                                    // Resize to model's expected input size
                                    val scaledBitmap = Bitmap.createScaledBitmap(currentBitmap, MODEL_WIDTH, MODEL_HEIGHT, true)
                                    if (currentBitmap !== scaledBitmap) { // Only recycle if a new bitmap was created
                                        currentBitmap.recycle()
                                    }
                                    currentBitmap = scaledBitmap
                                    Log.d(TAG, "Bitmap scaled.")

                                    // Convert bitmap to FloatBuffer (CHW format: RRR...GGG...BBB...)
                                    val floatBuffer = FloatBuffer.allocate(3 * MODEL_WIDTH * MODEL_HEIGHT)

                                    val intValues = IntArray(MODEL_WIDTH * MODEL_HEIGHT)
                                    currentBitmap.getPixels(intValues, 0, MODEL_WIDTH, 0, 0, MODEL_WIDTH, MODEL_HEIGHT)
                                    // The last bitmap in the chain (currentBitmap which is scaledBitmap) is now used for pixels and can be recycled.
                                    currentBitmap.recycle()
                                    Log.d(TAG, "Bitmap pixels extracted and final bitmap recycled.")

                                    for (i in 0 until MODEL_WIDTH * MODEL_HEIGHT) {
                                        val pixel = intValues[i]
                                        floatBuffer.put(((pixel shr 16 and 0xFF) / 255.0f)) // R
                                        floatBuffer.put(((pixel shr 8 and 0xFF) / 255.0f))  // G
                                        floatBuffer.put(((pixel and 0xFF) / 255.0f))        // B
                                    }
                                    floatBuffer.rewind()
                                    Log.d(TAG, "FloatBuffer populated.")

                                    val tensorShape = longArrayOf(1L, 3L, MODEL_HEIGHT.toLong(), MODEL_WIDTH.toLong())
                                    inputTensor = OnnxTensor.createTensor(ortEnv!!, floatBuffer, tensorShape)
                                    Log.d(TAG, "Input tensor created successfully: ${inputTensor.info}")

                                    Log.d(TAG, "Attempting to run inference with input name: $INPUT_NAME.")
                                    val results = session!!.run(Collections.singletonMap(INPUT_NAME, inputTensor))
                                    Log.d(TAG, "Inference run completed. Results object: ${results != null}")

                                    results.use { result ->
                                        Log.d(TAG, "Processing results. Output name to look for: $OUTPUT_NAME")
                                        
                                        var outputTensor: OnnxTensor? = null
                                        val availableOutputs = mutableListOf<String>()
                                        
                                        result.forEach { (name, value) ->
                                            availableOutputs.add(name)
                                            val tensor = value as? OnnxTensor
                                            val tensorInfo = tensor?.info
                                            Log.d(TAG, "Available output: $name, Info: $tensorInfo")
                                            
                                            if (name == OUTPUT_NAME) {
                                                outputTensor = tensor
                                            }
                                        }
                                        
                                        if (outputTensor == null) {
                                            Log.e(TAG, "Output tensor '$OUTPUT_NAME' is null. Available output names: $availableOutputs")
                                        } else {
                                            Log.d(TAG, "Output tensor '$OUTPUT_NAME' found. Info: ${outputTensor.info}")
                                            outputTensor.use { tensor ->
                                                val outputBuffer = tensor.floatBuffer
                                                val numDetectionsOutput = tensor.info.shape[2].toInt() // 8400
                                                val numElementsPerDetection = tensor.info.shape[1].toInt() // 84

                                                val detections = mutableListOf<Detection>()

                                                for (i in 0 until numDetectionsOutput) {
                                                    val baseIdx = i * numElementsPerDetection
                                                    
                                                    // YOLO v11 outputs: [x, y, w, h, class_scores...]
                                                    // Coordinates are already in pixel space, not normalized
                                                    val x = outputBuffer.get(baseIdx + 0)
                                                    val y = outputBuffer.get(baseIdx + 1)
                                                    val w = outputBuffer.get(baseIdx + 2)
                                                    val h = outputBuffer.get(baseIdx + 3)

                                                    // Convert from center coordinates to corner coordinates
                                                    val left = x - w / 2
                                                    val top = y - h / 2
                                                    val right = x + w / 2
                                                    val bottom = y + h / 2

                                                    // Find the class with highest score
                                                    var maxClassScore = 0f
                                                    var maxClassIdx = -1
                                                    for (j in 0 until (numElementsPerDetection - 4)) {
                                                        val rawScore = outputBuffer.get(baseIdx + 4 + j)
                                                        val classScore = 1f / (1f + kotlin.math.exp(-rawScore)) // Sigmoid
                                                        if (classScore > maxClassScore) {
                                                            maxClassScore = classScore
                                                            maxClassIdx = j
                                                        }
                                                    }
                                                    
                                                    // Debug: Log first few detections to understand the data
                                                    if (i < 5) {
                                                        Log.d(TAG, "Detection $i: x=$x, y=$y, w=$w, h=$h, maxScore=$maxClassScore, classIdx=$maxClassIdx")
                                                    }

                                                    // Only add detections with confidence above threshold and reasonable coordinates
                                                    if (maxClassScore > CONFIDENCE_THRESHOLD && 
                                                        left >= 0 && top >= 0 && right <= MODEL_WIDTH && bottom <= MODEL_HEIGHT &&
                                                        w > 10 && h > 10) { // Filter out very small boxes
                                                        val className = if (maxClassIdx >= 0 && maxClassIdx < CLASS_NAMES.size) CLASS_NAMES[maxClassIdx] else "Unknown"
                                                        detections.add(
                                                            Detection(
                                                                RectF(left, top, right, bottom),
                                                                className,
                                                                maxClassScore
                                                            )
                                                        )
                                                    }
                                                }
                                                
                                                // Apply Non-Maximum Suppression to reduce duplicate detections
                                                val filteredDetections = applyNMS(detections, IOU_THRESHOLD)
                                                if (filteredDetections.isNotEmpty()) {
                                                    Log.d(TAG, "Filtered detections (${filteredDetections.size}): $filteredDetections")
                                                    
                                                    // Update overlay with detections
                                                    overlayView?.updateDetections(
                                                        filteredDetections,
                                                        MODEL_WIDTH,
                                                        MODEL_HEIGHT
                                                    )
                                                } else {
                                                     Log.d(TAG, "No detections met confidence threshold $CONFIDENCE_THRESHOLD from $numDetectionsOutput potentials.")
                                                    
                                                    // Clear overlay when no detections
                                                    overlayView?.updateDetections(
                                                        emptyList(),
                                                        MODEL_WIDTH,
                                                        MODEL_HEIGHT
                                                    )
                                                }
                                            }
                                        }
                                    }
                                } catch (e: Exception) {
                                    Log.e(TAG, "Error during tensor creation or inference: ${e.localizedMessage}", e)
                                    // If currentBitmap was not recycled due to an exception before its explicit recycle call
                                    try {
                                        if (!currentBitmap.isRecycled) {
                                            Log.d(TAG, "Recycling bitmap in catch block due to error.")
                                            currentBitmap.recycle()
                                        }
                                    } catch (ex: Exception) {
                                        Log.w(TAG, "Could not recycle bitmap in catch block: ${ex.localizedMessage}")
                                    }
                                } finally {
                                    inputTensor?.close()
                                    Log.d(TAG, "Input tensor closed in finally block.")
                                }
                            } else {
                                Log.w(TAG, "Skipping inference: session, ortEnv, or modelLoaded is not ready. Session: $session, OrtEnv: $ortEnv, ModelLoaded: $isModelLoadedState")
                                // If originalBitmap was created but conditions for inference weren't met, recycle it.
                                 if (!originalBitmap.isRecycled) {
                                    Log.d(TAG, "Recycling originalBitmap in else block as inference conditions not met.")
                                    originalBitmap.recycle()
                                }
                            }
                            imageProxy.close()
                        })
                    }

                val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
                cameraProvider.unbindAll() // Unbind use cases before rebinding
                cameraProvider.bindToLifecycle(
                    this, cameraSelector, cameraPreview, imageAnalysis
                )
                Log.d(TAG, "CameraX use cases bound to lifecycle.")

            } catch (exc: Exception) {
                Log.e(TAG, "Use case binding failed", exc)
                Toast.makeText(this, "Failed to start camera: ${exc.message}", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }


    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        session?.close()
        ortEnv?.close()
        Log.d(TAG, "onDestroy called, resources released.")
    }
}

@Composable
fun Greeting(name: String, isModelLoaded: Boolean, modifier: Modifier = Modifier) {
    Text(
        text = "Hello $name! (Model loaded: $isModelLoaded)",
        modifier = modifier
    )
}

@Preview(showBackground = true)
@Composable
fun GreetingPreview() {
    Test3Theme {
        Greeting("Android", isModelLoaded = true)
    }
}

data class Detection(
    val boundingBox: RectF,
    val className: String,
    val confidence: Float
)
