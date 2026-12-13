package com.rashid.photo3d

import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import android.webkit.JavascriptInterface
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

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        WebView.setWebContentsDebuggingEnabled(true)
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
        if (saved != null) web.restoreState(saved) else web.loadUrl("https://$HOST/assets/www/index.html")
    }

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
        fun tripoRun(pngB64: String, res: Int) {
            if (busy) return
            busy = true
            Thread {
                try {
                    val bytes = Base64.decode(pngB64, Base64.DEFAULT)
                    val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                    val t0 = System.currentTimeMillis()
                    val mesh = tripo.run(bmp, res.coerceIn(64, 192)) { stage, pct, text ->
                        toJs(JSONObject().put("type", "progress").put("stage", stage).put("pct", pct).put("text", text))
                    }
                    val f = File(filesDir, "mesh.bin")
                    mesh.writeTo(f)
                    toJs(JSONObject().put("type", "done").put("file", "/local/mesh.bin").put("nv", mesh.nv).put("nf", mesh.nf)
                        .put("ms", System.currentTimeMillis() - t0))
                } catch (e: OutOfMemoryError) {
                    tripo.release()
                    toJs(JSONObject().put("type", "error").put("msg", "Not enough memory on this phone. Close other apps or use a lower detail."))
                } catch (e: Throwable) {
                    toJs(JSONObject().put("type", "error").put("msg", e.message ?: e.toString()))
                } finally { busy = false }
            }.start()
        }
    }
}
