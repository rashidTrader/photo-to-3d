package com.rashid.photo3d

import android.app.Activity
import android.app.ActivityManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.IntentFilter
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.content.ContentValues
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import android.webkit.JavascriptInterface
import android.webkit.RenderProcessGoneDetail
import android.view.ViewGroup
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileInputStream
import java.io.InputStream

/** The app is the same page as the claude.ai artifact, served from the APK, plus TripoSR running natively. */
class MainActivity : Activity() {
    companion object {
        const val HOST = "appassets.androidplatform.net"
        private const val PICK = 7
    }

    private lateinit var web: WebView
    private var fileCb: ValueCallback<Array<Uri>>? = null
    private val tripo by lazy { TripoSR(this) }
    @Volatile private var busy = false
    @Volatile private var running = false
    @Volatile private var lastBeat = 0L
    private val main = Handler(Looper.getMainLooper())

    // messages from the TripoSR process
    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context, i: Intent) {
            val j = JSONObject(i.getStringExtra("json") ?: return)
            lastBeat = SystemClock.elapsedRealtime()
            val t = j.optString("type")
            if (t == "beat") return
            if (t == "done" || t == "error") { running = false; busy = false }
            toJs(j)
        }
    }
    // if the TripoSR process goes quiet, Android stopped it (almost always: out of memory)
    private val watchdog = object : Runnable {
        override fun run() {
            if (!running) return
            if (SystemClock.elapsedRealtime() - lastBeat > 15000) {
                running = false; busy = false
                Diag.log(this@MainActivity, "TripoSR process went silent (stopped by Android)")
                toJs(JSONObject().put("type", "error").put("msg", "TripoSR was stopped by the phone, most likely for lack of memory. Close other apps and try Fast."))
                return
            }
            main.postDelayed(this, 3000)
        }
    }

    private fun freeMemMb(): Long {
        val mi = ActivityManager.MemoryInfo(); (getSystemService(ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mi)
        return mi.availMem / 1_000_000
    }

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        WebView.setWebContentsDebuggingEnabled(true)
        Diag.log(this, "app opened (build ${BuildConfig.VERSION_NAME}, ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, ${Build.SUPPORTED_ABIS.firstOrNull()}, RAM ${(getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager).let { am -> android.app.ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }.totalMem shr 20 }} MB)")
        makeWeb()
        if (Build.VERSION.SDK_INT >= 33) registerReceiver(receiver, IntentFilter(TripoService.ACTION), Context.RECEIVER_NOT_EXPORTED)
        else registerReceiver(receiver, IntentFilter(TripoService.ACTION))
        if (saved != null) web.restoreState(saved) else web.loadUrl("https://$HOST/assets/www/index.html")
    }

    private fun makeWeb() {
        web = WebView(this)
        setContentView(web)
        web.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            databaseEnabled = true
            allowFileAccess = false
            mediaPlaybackRequiresUserGesture = false
            useWideViewPort = true
            loadWithOverviewMode = true
        }
        web.addJavascriptInterface(Bridge(), "Android")
        web.webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(view: WebView, req: WebResourceRequest): WebResourceResponse? = serve(req.url)
            // The page runs in its own process. If Android stops it (usually for memory), the default is to close the
            // whole app; instead, rebuild the page in safe mode and keep going.
            override fun onRenderProcessGone(view: WebView, detail: RenderProcessGoneDetail): Boolean {
                Diag.log(this@MainActivity, "page process stopped (${if (detail.didCrash()) "crashed" else "killed by Android for memory"})")
                (view.parent as? ViewGroup)?.removeView(view); view.destroy()
                makeWeb()
                web.loadUrl("https://$HOST/assets/www/index.html#safe")
                return true
            }
            override fun shouldOverrideUrlLoading(view: WebView, req: WebResourceRequest): Boolean {
                if (req.url.host == HOST) return false
                runCatching { startActivity(Intent(Intent.ACTION_VIEW, req.url)) }
                return true
            }
        }
        web.webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(w: WebView, cb: ValueCallback<Array<Uri>>, p: FileChooserParams): Boolean {
                fileCb?.onReceiveValue(null)
                fileCb = cb
                val pick = Intent(Intent.ACTION_GET_CONTENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/*")
                val cam = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
                val chooser = Intent.createChooser(pick, "Choose photo")
                runCatching { startActivityForResult(chooser, PICK) }.onFailure { fileCb = null; cb.onReceiveValue(null); return false }
                return true
            }
        }
    }

    override fun onDestroy() { runCatching { unregisterReceiver(receiver) }; super.onDestroy() }

    override fun onSaveInstanceState(out: Bundle) { super.onSaveInstanceState(out); web.saveState(out) }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(req: Int, res: Int, data: Intent?) {
        super.onActivityResult(req, res, data)
        if (req == PICK) {
            val u = data?.data
            fileCb?.onReceiveValue(if (res == RESULT_OK && u != null) arrayOf(u) else null)
            fileCb = null
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() { if (web.canGoBack()) web.goBack() else super.onBackPressed() }

    /** Serves the page, its libraries and models from the APK, and the finished mesh from app storage. */
    private fun serve(uri: Uri): WebResourceResponse? {
        if (uri.host != HOST) return null
        val path = uri.path ?: return null
        return try {
            val (stream, name) = when {
                path.startsWith("/assets/") -> assets.open(path.removePrefix("/assets/")) to path
                path.startsWith("/_blob/") -> assets.open("blob/" + path.removePrefix("/_blob/")) to "model.zip"
                path.startsWith("/local/") -> FileInputStream(File(filesDir, path.removePrefix("/local/").replace("..", ""))) to path
                else -> return null
            }
            response(stream, mime(name), 200)
        } catch (e: Exception) {
            response(ByteArrayInputStream("not found".toByteArray()), "text/plain", 404)
        }
    }

    private fun response(s: InputStream, mime: String, code: Int) = WebResourceResponse(
        mime, if (mime.startsWith("text/") || mime.endsWith("javascript")) "utf-8" else null, code, if (code == 200) "OK" else "Not Found",
        mapOf("Access-Control-Allow-Origin" to "*", "Cache-Control" to "no-cache"), s
    )

    private fun mime(n: String) = when (n.substringAfterLast('.', "").lowercase()) {
        "html" -> "text/html"; "js", "mjs" -> "text/javascript"; "css" -> "text/css"; "wasm" -> "application/wasm"
        "json" -> "application/json"; "png" -> "image/png"; "jpg", "jpeg" -> "image/jpeg"; "svg" -> "image/svg+xml"
        "zip" -> "application/zip"; else -> "application/octet-stream"
    }

    private fun toJs(o: JSONObject) = runOnUiThread { web.evaluateJavascript("window.__tripo&&window.__tripo(${o})", null) }

    inner class Bridge {
        @JavascriptInterface
        fun saveFile(name: String, b64: String): Boolean = try {
            val bytes = Base64.decode(b64, Base64.DEFAULT)
            val clean = name.replace(Regex("[^A-Za-z0-9._-]"), "_")
            if (Build.VERSION.SDK_INT >= 29) {
                val v = ContentValues().apply {
                    put(MediaStore.Downloads.DISPLAY_NAME, clean)
                    put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/PhotoTo3D")
                }
                val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v)!!
                contentResolver.openOutputStream(uri)!!.use { it.write(bytes) }
            } else {
                val d = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "PhotoTo3D").apply { mkdirs() }
                File(d, clean).writeBytes(bytes)
            }
            runOnUiThread { Toast.makeText(this@MainActivity, "Saved to Downloads/PhotoTo3D/$clean", Toast.LENGTH_LONG).show() }
            true
        } catch (e: Exception) {
            runOnUiThread { Toast.makeText(this@MainActivity, "Could not save: ${e.message}", Toast.LENGTH_LONG).show() }
            false
        }

        @JavascriptInterface
        fun tripoInfo(): String = JSONObject().put("ready", tripo.ready()).put("total", TripoSR.TOTAL_BYTES).put("busy", busy).toString()

        @JavascriptInterface
        fun tripoDownload() {
            if (busy) return
            busy = true
            Thread {
                try {
                    tripo.download { got, total -> toJs(JSONObject().put("type", "download").put("got", got).put("total", total)) }
                    toJs(JSONObject().put("type", "downloaded"))
                } catch (e: Throwable) {
                    toJs(JSONObject().put("type", "error").put("msg", "Download failed: ${e.message}"))
                } finally { busy = false }
            }.start()
        }

        @JavascriptInterface
        fun log(msg: String) = Diag.log(this@MainActivity, msg.take(300))

        @JavascriptInterface
        fun diagText(): String = Diag.file(this@MainActivity).let { if (it.exists()) it.readText() else "" }

        @JavascriptInterface
        fun diagClear() { Diag.file(this@MainActivity).delete() }

        /** Put the whole log on the clipboard, so it can be pasted into a chat. */
        @JavascriptInterface
        fun diagCopy(): Boolean = runCatching {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as android.content.ClipboardManager
            cm.setPrimaryClip(android.content.ClipData.newPlainText("Photo to 3D log", Diag.file(this@MainActivity).readText().takeLast(20000)))
            true
        }.getOrDefault(false)

        /** What happened last time, if TripoSR did not finish (for example the phone stopped it). */
        @JavascriptInterface
        fun tripoLast(): String {
            val f = File(filesDir, "tripo_last.txt")
            val t = if (f.exists()) f.readText() else "done"
            return if (t == "done" || running) "" else t
        }

        @JavascriptInterface
        fun freeMemory(): Long = freeMemMb()

        @JavascriptInterface
        fun tripoRun(pngB64: String, resWanted: Int) {
            if (busy) return
            val free = freeMemMb()
            if (free < 500) {
                toJs(JSONObject().put("type", "error").put("msg", "Only $free MB of memory is free. Close other apps (or restart the phone) and try again."))
                return
            }
            // a lower grid when memory is short
            val res = if (free < 1000) minOf(resWanted, 96) else resWanted
            busy = true; running = true
            Diag.log(this@MainActivity, "TripoSR start, detail $res")
            try {
                val f = File(filesDir, "tripo_in.png"); f.writeBytes(Base64.decode(pngB64, Base64.DEFAULT))
                lastBeat = SystemClock.elapsedRealtime()
                startService(Intent(this@MainActivity, TripoService::class.java).putExtra("png", f.path).putExtra("res", res))
                if (res != resWanted) toJs(JSONObject().put("type", "progress").put("stage", 1).put("pct", 2).put("text", "Memory is short, so using Fast detail"))
                main.postDelayed(watchdog, 5000)
            } catch (e: Throwable) {
                busy = false; running = false
                toJs(JSONObject().put("type", "error").put("msg", e.message ?: e.toString()))
            }
        }
    }
}
