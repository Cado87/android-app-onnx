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

// Letterbox padding function for YOLO input preprocessing
private fun createLetterboxBitmap(originalBitmap: Bitmap, targetWidth: Int, targetHeight: Int): Bitmap {
    val originalWidth = originalBitmap.width
    val originalHeight = originalBitmap.height
    
    Log.d("Letterbox", "Original: ${originalWidth}x${originalHeight}, Target: ${targetWidth}x${targetHeight}")
    
    // Calculate scaling factor to fit the image within target dimensions while maintaining aspect ratio
    val scale = minOf(targetWidth.toFloat() / originalWidth, targetHeight.toFloat() / originalHeight)
    
    val scaledWidth = (originalWidth * scale).toInt()
    val scaledHeight = (originalHeight * scale).toInt()
    
    Log.d("Letterbox", "Scale: $scale, Scaled: ${scaledWidth}x${scaledHeight}")
    
    // Scale the image
    val scaledBitmap = Bitmap.createScaledBitmap(originalBitmap, scaledWidth, scaledHeight, true)
    
    // Debug: Check if the scaled bitmap has valid pixels
    val scaledTestPixels = IntArray(10)
    scaledBitmap.getPixels(scaledTestPixels, 0, 10, 0, 0, 10, 1)
    Log.d("Letterbox", "Scaled test pixels: ${scaledTestPixels.slice(0..9).toList()}")
    
    // Create a new bitmap with target dimensions and fill with black (padding)
    val letterboxedBitmap = Bitmap.createBitmap(targetWidth, targetHeight, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(letterboxedBitmap)
    canvas.drawColor(Color.BLACK) // Fill with black padding
    
    // Calculate position to center the scaled image
    val left = (targetWidth - scaledWidth) / 2
    val top = (targetHeight - scaledHeight) / 2
    
    Log.d("Letterbox", "Position: left=$left, top=$top")
    
    // Create a Paint object for drawing
    val paint = Paint().apply {
        isAntiAlias = true
        isFilterBitmap = true
    }
    
    // Draw the scaled image centered on the canvas
    canvas.drawBitmap(scaledBitmap, left.toFloat(), top.toFloat(), paint)
    
    // Debug: Check if the canvas drawing worked
    Log.d("Letterbox", "Canvas drawing completed. Checking result...")
    
    // Debug: Check if the letterboxed bitmap has valid pixels
    // Check the top-left corner (should be black padding)
    val testPixelsTopLeft = IntArray(10)
    letterboxedBitmap.getPixels(testPixelsTopLeft, 0, 10, 0, 0, 10, 1)
    Log.d("Letterbox", "Letterboxed test pixels (top-left): ${testPixelsTopLeft.slice(0..9).toList()}")
    
    // Check the center area (should have image data)
    val testPixelsCenter = IntArray(10)
    letterboxedBitmap.getPixels(testPixelsCenter, 0, 10, left, top, 10, 1)
    Log.d("Letterbox", "Letterboxed test pixels (center): ${testPixelsCenter.slice(0..9).toList()}")
    
    // Recycle the scaled bitmap
    scaledBitmap.recycle()
    
    return letterboxedBitmap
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
            val iou = calculateIoU(detection.boundingBox, selected.boundingBox)
            
            // More aggressive NMS: if same class and high overlap, reject
            if (detection.className == selected.className && iou > iouThreshold) {
                shouldAdd = false
                break
            }
            // If different classes but still high overlap, use even stricter threshold
            else if (iou > iouThreshold * 0.5f) {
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
        private const val CONFIDENCE_THRESHOLD = 0.7f // Increased threshold
        private const val IOU_THRESHOLD = 0.2f // More aggressive NMS filtering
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

                            // Debug: Check original bitmap from camera
                            Log.d(TAG, "Original bitmap: ${currentBitmap.width}x${currentBitmap.height}, config: ${currentBitmap.config}")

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
                                    
                                    // Debug: Check rotated bitmap
                                    Log.d(TAG, "Rotated bitmap: ${currentBitmap.width}x${currentBitmap.height}, config: ${currentBitmap.config}")

                                    // Apply letterbox padding to maintain aspect ratio
                                    val letterboxedBitmap = createLetterboxBitmap(currentBitmap, MODEL_WIDTH, MODEL_HEIGHT)
                                    if (currentBitmap !== letterboxedBitmap) { // Only recycle if a new bitmap was created
                                        currentBitmap.recycle()
                                    }
                                    currentBitmap = letterboxedBitmap
                                    Log.d(TAG, "Bitmap letterboxed.")

                                    // Debug: Check bitmap properties before pixel extraction
                                    Log.d(TAG, "Letterboxed bitmap: ${currentBitmap.width}x${currentBitmap.height}, config: ${currentBitmap.config}")
                                    
                                    // Convert bitmap to FloatBuffer (CHW format: RRR...GGG...BBB...)
                                    val floatBuffer = FloatBuffer.allocate(3 * MODEL_WIDTH * MODEL_HEIGHT)
                                    val intValues = IntArray(MODEL_WIDTH * MODEL_HEIGHT)
                                    currentBitmap.getPixels(intValues, 0, MODEL_WIDTH, 0, 0, MODEL_WIDTH, MODEL_HEIGHT)
                                    Log.d(TAG, "First 10 intValues after getPixels: ${intValues.slice(0..9)}")
                                    
                                    val centerRow = MODEL_HEIGHT / 2
                                    val leftPadding = (MODEL_WIDTH - rotatedBitmap.width) / 2
                                    // Debug: Log 10 intValues from the image region of the center row (should be image, not padding)
                                    val imageRegionStart = centerRow * MODEL_WIDTH + leftPadding
                                    val imageRegionIntValues = intValues.slice(imageRegionStart until imageRegionStart + 10)
                                    Log.d(TAG, "10 intValues from image region of center row: $imageRegionIntValues")
                                    currentBitmap.recycle()
                                    Log.d(TAG, "Bitmap pixels extracted and final bitmap recycled.")

                                    // Fill FloatBuffer in CHW order
                                    for (c in 0..2) { // 0=R, 1=G, 2=B
                                        for (i in 0 until MODEL_WIDTH * MODEL_HEIGHT) {
                                            val pixel = intValues[i]
                                            val value = when (c) {
                                                0 -> (pixel shr 16 and 0xFF) / 255.0f // R
                                                1 -> (pixel shr 8 and 0xFF) / 255.0f  // G
                                                2 -> (pixel and 0xFF) / 255.0f        // B
                                                else -> 0f
                                            }
                                            floatBuffer.put(value)
                                        }
                                    }
                                    floatBuffer.rewind()
                                    Log.d(TAG, "FloatBuffer populated (CHW order).")
                                    
                                    // Debug: Log some pixel values to verify input is changing
                                    val samplePixels = mutableListOf<Float>()
                                    for (i in 0 until 10) {
                                        samplePixels.add(floatBuffer.get(i)) // R channel in CHW order
                                    }
                                    floatBuffer.rewind() // Reset position
                                    Log.d(TAG, "Sample pixel values (R channel, CHW): $samplePixels")
                                    // Debug: Log 10 R channel values from the image region of the center row of the FloatBuffer
                                    val imageRegionRChannel = mutableListOf<Float>()
                                    for (i in 0 until 10) {
                                        imageRegionRChannel.add(floatBuffer.get(centerRow * MODEL_WIDTH + leftPadding + i))
                                    }
                                    floatBuffer.rewind()
                                    Log.d(TAG, "10 R channel values from image region of center row (CHW): $imageRegionRChannel")

                                    // Add timestamp to verify we're processing different frames
                                    val timestamp = System.currentTimeMillis()
                                    Log.d(TAG, "Processing frame at timestamp: $timestamp")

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

                                                    // YOLO11 output format: [x, y, w, h, class_scores...]
                                                    // Try sigmoid approach with very high threshold
                                                    var maxClassScore = 0f
                                                    var maxClassIdx = -1
                                    
                                                    // Calculate confidence for each class
                                                    for (j in 0 until (numElementsPerDetection - 4)) {
                                                        val rawScore = outputBuffer.get(baseIdx + 4 + j)
                                                        // Apply sigmoid with scaling to reduce extreme values
                                                        val scaledScore = rawScore * 0.1f // Scale down raw scores
                                                        val sigmoidScore = 1f / (1f + kotlin.math.exp(-scaledScore))
                                                        if (sigmoidScore > maxClassScore) {
                                                            maxClassScore = sigmoidScore
                                                            maxClassIdx = j
                                                        }
                                                    }
                                                    
                                                    // Debug: Log first few detections to understand the data
                                                    if (i < 5) {
                                                        val className = if (maxClassIdx >= 0 && maxClassIdx < CLASS_NAMES.size) CLASS_NAMES[maxClassIdx] else "Unknown"
                                                        Log.d(TAG, "Detection $i: x=$x, y=$y, w=$w, h=$h, maxScore=$maxClassScore, classIdx=$maxClassIdx, class=$className")
                                                        
                                                        // Log raw class scores and sigmoid scores for first few classes
                                                        if (i < 2) {
                                                            val rawScores = mutableListOf<Float>()
                                                            val sigmoidScores = mutableListOf<Float>()
                                                            for (j in 0 until minOf(10, numElementsPerDetection - 4)) {
                                                                val raw = outputBuffer.get(baseIdx + 4 + j)
                                                                val scaled = raw * 0.1f // Scale down raw scores
                                                                val sigmoid = 1f / (1f + kotlin.math.exp(-scaled))
                                                                rawScores.add(raw)
                                                                sigmoidScores.add(sigmoid)
                                                            }
                                                            Log.d(TAG, "Raw scores for detection $i: $rawScores")
                                                            Log.d(TAG, "Sigmoid scores for detection $i: $sigmoidScores")
                                                        }
                                                    }

                                                    val className = if (maxClassIdx >= 0 && maxClassIdx < CLASS_NAMES.size) CLASS_NAMES[maxClassIdx] else "Unknown"
                                                    
                                                    // Special handling for person detections - be extra strict
                                                    val personThreshold = if (className == "person") 0.6f else CONFIDENCE_THRESHOLD
                                                    
                                                    // Only add detections with confidence above threshold and reasonable coordinates
                                                    if (maxClassScore > personThreshold && 
                                                        left >= 0 && top >= 0 && right <= MODEL_WIDTH && bottom <= MODEL_HEIGHT &&
                                                        w > 10 && h > 10 && // Minimum size for any detection
                                                        w < MODEL_WIDTH * 0.9 && h < MODEL_HEIGHT * 0.9 && // Maximum size limits
                                                        w / h > 0.1 && w / h < 10.0) { // Reasonable aspect ratios
                                                        
                                                        // Additional check: person detections should be in reasonable locations
                                                        val isReasonablePersonLocation = if (className == "person") {
                                                            // Don't detect people in the very top or bottom of the image
                                                            top > 20 && bottom < MODEL_HEIGHT - 20 &&
                                                            // Don't detect people that are too small relative to image
                                                            w > MODEL_WIDTH * 0.03 && h > MODEL_HEIGHT * 0.05
                                                        } else true
                                                        
                                                        if (isReasonablePersonLocation) {
                                                            detections.add(
                                                                Detection(
                                                                    RectF(left, top, right, bottom),
                                                                    className,
                                                                    maxClassScore
                                                                )
                                                            )
                                                        }
                                                    }
                                                }
                                                
                                                Log.d(TAG, "Raw detections before filtering: ${detections.size}")
                                                if (detections.isNotEmpty()) {
                                                    val personDetections = detections.filter { it.className == "person" }
                                                    Log.d(TAG, "Person detections: ${personDetections.size}, confidences: ${personDetections.map { String.format("%.3f", it.confidence) }}")
                                                }
                                                
                                                // Apply Non-Maximum Suppression to reduce duplicate detections
                                                val filteredDetections = applyNMS(detections, IOU_THRESHOLD)
                                                Log.d(TAG, "Detections after NMS: ${filteredDetections.size}")
                                                
                                                if (filteredDetections.isNotEmpty()) {
                                                    Log.d(TAG, "Final detections: ${filteredDetections.map { "${it.className}(${String.format("%.2f", it.confidence)})" }}")
                                                    
                                                    // Scale detections from model space to camera preview space
                                                    val scaledDetections = filteredDetections.map { detection ->
                                                        val scaleX = previewView?.width?.toFloat()?.div(MODEL_WIDTH) ?: 1f
                                                        val scaleY = previewView?.height?.toFloat()?.div(MODEL_HEIGHT) ?: 1f
                                                        
                                                        val scaledBoundingBox = RectF(
                                                            detection.boundingBox.left * scaleX,
                                                            detection.boundingBox.top * scaleY,
                                                            detection.boundingBox.right * scaleX,
                                                            detection.boundingBox.bottom * scaleY
                                                        )
                                                        
                                                        Detection(scaledBoundingBox, detection.className, detection.confidence)
                                                    }
                                                    
                                                    // Update overlay with scaled detections
                                                    overlayView?.updateDetections(
                                                        scaledDetections,
                                                        previewView?.width ?: MODEL_WIDTH,
                                                        previewView?.height ?: MODEL_HEIGHT
                                                    )
                                                } else {
                                                     Log.d(TAG, "No detections met confidence threshold $CONFIDENCE_THRESHOLD from $numDetectionsOutput potentials.")
                                                    
                                                    // Clear overlay when no detections
                                                    overlayView?.updateDetections(
                                                        emptyList(),
                                                        previewView?.width ?: MODEL_WIDTH,
                                                        previewView?.height ?: MODEL_HEIGHT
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
