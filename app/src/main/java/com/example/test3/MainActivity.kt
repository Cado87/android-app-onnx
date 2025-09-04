package com.example.test3

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.result.ActivityResultLauncher
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.example.test3.ui.theme.Test3Theme
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview as CameraXPreview // Aliased import
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var isModelLoadedState by mutableStateOf(false)

    private lateinit var cameraExecutor: ExecutorService
    private var previewView: PreviewView? = null // To hold the reference to PreviewView

    private val requestPermissionLauncher: ActivityResultLauncher<String> =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted: Boolean ->
            if (isGranted) {
                Toast.makeText(this, "Permission Granted", Toast.LENGTH_SHORT).show()
                previewView?.let { pv -> startCamera(pv) }
            } else {
                Toast.makeText(this, "Permission Denied", Toast.LENGTH_SHORT).show()
            }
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
                        AndroidView(
                            factory = { context ->
                                PreviewView(context).apply {
                                    this@MainActivity.previewView = this
                                    layoutParams = android.view.ViewGroup.LayoutParams(
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                                        android.view.ViewGroup.LayoutParams.MATCH_PARENT
                                    )
                                    if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                                        startCamera(this)
                                    }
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

    private fun requestCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED -> {
                Toast.makeText(this, "Camera permission already granted.", Toast.LENGTH_SHORT).show()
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

    private fun startCamera(pv: PreviewView) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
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
                        // This is where you will process the frame for object detection
                        // For now, just log and close
                        Log.d("MainActivity", "Frame received: ${imageProxy.width}x${imageProxy.height}")
                        imageProxy.close() // IMPORTANT: Close the image proxy to free up the buffer
                    })
                }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, cameraSelector, cameraPreview, imageAnalysis // Add imageAnalysis here
                )
                Log.d("MainActivity", "CameraX Preview and ImageAnalysis started successfully.")
            } catch (exc: Exception) {
                Log.e("MainActivity", "Use case binding failed", exc)
                Toast.makeText(this, "Failed to start camera: ${exc.message}", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun loadModel() {
        try {
            val modelPath = "yolo11n.onnx"
            val modelBytes = assets.open(modelPath).readBytes()
            session = ortEnv?.createSession(modelBytes, OrtSession.SessionOptions())
            isModelLoadedState = session != null
            if (isModelLoadedState && session == null) { 
                 Toast.makeText(this, "Model loaded but session is null. This shouldn't happen.", Toast.LENGTH_LONG).show()
            } else if (!isModelLoadedState && ortEnv != null) { 
                 Toast.makeText(this, "ORT Environment initialized, but session creation failed.", Toast.LENGTH_LONG).show()
            }
        } catch (e: Exception) {
            e.printStackTrace()
            isModelLoadedState = false
            Toast.makeText(this, "Failed to load model: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        session?.close()
        ortEnv?.close()
        cameraExecutor.shutdown()
        ProcessCameraProvider.getInstance(this).get().unbindAll()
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
