package id.rispro.beefbenchmarking
import android.app.Activity
import android.content.pm.ApplicationInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.view.WindowManager
import android.widget.TextView
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.Locale
import kotlin.concurrent.thread

// One launch = one (condition, fold, model, resolution, repeat) job, driven from the PC over adb (see cells B7-B9 in benchmark.py).
// No extras  -> only creates the folders under getExternalFilesDir and stays idle (the PC then pushes models/images there).
// With extras -> loads the model, runs warm-up + every image of images/res<res>, writes out/<tag>.csv then out/<tag>.done (or .error), exits.
//
// Design: EVERY model is timed on the SAME image set. Only the pixel resolution of that set changes (images/res2432, images/res1216,
// images/res640, ...), so decode / preprocess cost can be attributed to the input resolution and not to the dataset or the architecture.

private const val SIZE = 224
private const val LITERT_VERSION = "1.4.2"   // keep identical to the dependency in app/build.gradle.kts (it is written to the CSV)
private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)   // same as ptq_audit.py: resize 224x224 -> /255 -> ImageNet mean/std -> NHWC float32
private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

class MainActivity : Activity() {
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        status = TextView(this).apply { textSize = 16f; setPadding(32, 96, 32, 32) }
        setContentView(status)

        val root = getExternalFilesDir(null) ?: run { status.text = "no external files dir"; return }
        listOf("models", "images", "out").forEach { File(root, it).mkdirs() }

        val cond = intent.getStringExtra("cond")
        if (cond == null) { status.text = "ready\n${root.path}"; return }
        val fold = intent.getIntExtra("fold", 0)
        val model = intent.getStringExtra("model") ?: ""
        val res = intent.getIntExtra("res", 0)             // side length in px of the image set to use: images/res<res>
        val repeat = intent.getIntExtra("repeat", 1)
        val threads = intent.getIntExtra("threads", 1)
        val warmup = intent.getIntExtra("warmup", 5)
        val tag = "${cond}_f${fold}_${model}_res${res}_r$repeat"
        status.text = "running $tag"

        thread {
            val out = File(root, "out")
            try {
                File(out, "$tag.csv").writeText(benchmark(root, cond, fold, model, res, repeat, threads, warmup))
                File(out, "$tag.done").writeText("ok")
            } catch (t: Throwable) {
                File(out, "$tag.error").writeText(t.stackTraceToString())
            }
            runOnUiThread { finish() }
        }
    }

    private fun benchmark(root: File, cond: String, fold: Int, model: String, res: Int, repeat: Int, threads: Int, warmup: Int): String {
        require(res > 0) { "missing 'res' extra (pass --ei res <pixels>)" }
        val modelFile = File(root, "models/${cond}_f${fold}_$model.tflite")
        val imageDir = File(root, "images/res$res")
        val images = imageDir
            .listFiles { f -> f.isFile && f.extension.lowercase() in setOf("jpg", "jpeg", "png") }
            ?.sortedBy { it.name } ?: emptyList()
        require(modelFile.exists()) { "missing ${modelFile.path}" }
        require(images.isNotEmpty()) { "no images in images/res$res" }

        val input = ByteBuffer.allocateDirect(4 * SIZE * SIZE * 3).order(ByteOrder.nativeOrder())
        val output = Array(1) { FloatArray(3) }
        val pixels = IntArray(SIZE * SIZE)

        // ---- model load: map the file + create the interpreter (XNNPACK on, like the kernel benchmark) + allocate tensors ----
        val t0 = System.nanoTime()
        val mapped = FileInputStream(modelFile).use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, modelFile.length()) }
        val interp = Interpreter(mapped, Interpreter.Options().setNumThreads(threads).setUseXNNPACK(true))
        interp.allocateTensors()
        val loadMs = (System.nanoTime() - t0) / 1e6
        check(interp.getInputTensor(0).shape().contentEquals(intArrayOf(1, SIZE, SIZE, 3))) { "unexpected input shape" }
        check(interp.getOutputTensor(0).shape().contentEquals(intArrayOf(1, 3))) { "unexpected output shape" }

        // ---- one image, full pipeline: decode -> resize/normalise/fill -> invoke -> argmax ----
        // returns [decode_ms, preprocess_ms, invoke_ms, e2e_ms, pred, logit0, logit1, logit2, decoded_w, decoded_h]
        fun runOne(f: File): DoubleArray {
            val a = System.nanoTime()
            val bmp = BitmapFactory.decodeFile(f.path) ?: error("cannot decode ${f.name}")
            val b = System.nanoTime()
            val w = bmp.width
            val h = bmp.height
            val sc = Bitmap.createScaledBitmap(bmp, SIZE, SIZE, true)
            sc.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
            input.rewind()
            for (p in pixels) {
                input.putFloat((((p shr 16) and 255) / 255f - MEAN[0]) / STD[0])
                input.putFloat((((p shr 8) and 255) / 255f - MEAN[1]) / STD[1])
                input.putFloat(((p and 255) / 255f - MEAN[2]) / STD[2])
            }
            input.rewind()
            val c = System.nanoTime()
            interp.run(input, output)
            val d = System.nanoTime()
            val l = output[0]
            var best = 0
            for (i in 1 until l.size) if (l[i] > l[best]) best = i
            val e = System.nanoTime()
            if (sc !== bmp) sc.recycle()
            bmp.recycle()
            return doubleArrayOf((b - a) / 1e6, (c - b) / 1e6, (d - c) / 1e6, (e - a) / 1e6, best.toDouble(),
                l[0].toDouble(), l[1].toDouble(), l[2].toDouble(), w.toDouble(), h.toDouble())
        }

        for (i in 0 until warmup) runOne(images[i % images.size])      // not recorded
        val results = images.map { runOne(it) }                        // one pass over the image set, all recorded

        val mi = Debug.MemoryInfo()
        Debug.getMemoryInfo(mi)
        val pssMb = mi.totalPss / 1024.0                               // process PSS after the timed pass (same value on every row of this launch)
        val nativeMb = Debug.getNativeHeapAllocatedSize() / 1048576.0
        interp.close()

        val debuggable = (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
        fun f4(x: Double) = String.format(Locale.US, "%.4f", x)
        val sb = StringBuilder("condition,fold,model,res,run,image,pred,logit0,logit1,logit2,img_w,img_h,decode_ms,preprocess_ms,load_ms,invoke_ms,e2e_ms," +
                "pss_mb,native_heap_mb,threads,litert,sdk,debuggable\n")
        images.forEachIndexed { i, f ->
            val r = results[i]
            sb.append("$cond,$fold,$model,$res,$repeat,${f.name},${r[4].toInt()},${f4(r[5])},${f4(r[6])},${f4(r[7])},${r[8].toInt()},${r[9].toInt()},")
            sb.append("${f4(r[0])},${f4(r[1])},${f4(loadMs)},${f4(r[2])},${f4(r[3])},${f4(pssMb)},${f4(nativeMb)},")
            sb.append("$threads,$LITERT_VERSION,${Build.VERSION.SDK_INT},$debuggable\n")
        }
        return sb.toString()
    }
}
