package com.rashid.photo3d

import android.util.Log
import android.webkit.WebView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** The whole app the way the user uses it: open, choose a photo (phone AI runs), press TripoSR, wait for the model. */
@RunWith(AndroidJUnit4::class)
class FullAppTest {
    private fun js(sc: ActivityScenario<MainActivity>, code: String): String {
        var out = ""; val l = CountDownLatch(1)
        sc.onActivity { a ->
            val f = MainActivity::class.java.getDeclaredField("web"); f.isAccessible = true
            (f.get(a) as WebView).evaluateJavascript(code) { out = it ?: ""; l.countDown() }
        }
        l.await(20, TimeUnit.SECONDS); return out
    }
    private fun log(s: String) = Log.i("APPTEST", s)

    @Test
    fun photoThenTripo() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        InstrumentationRegistry.getInstrumentation().context.assets.open("creature.jpg").use { i -> File(ctx.filesDir, "in.jpg").outputStream().use { i.copyTo(it) } }
        val t = TripoSR(ctx); if (!t.ready()) t.download { _, _ -> }
        log("models ready ${t.ready()}")
        val sc = ActivityScenario.launch(MainActivity::class.java)
        val state = "(()=>{try{return [document.getElementById('stat').textContent,document.getElementById('phoneOut')&&document.getElementById('phoneOut').textContent,document.getElementById('trOut').textContent,!!(window.st&&st.cutout),document.getElementById('trRun').disabled].join(' | ')}catch(e){return 'ERR '+e}})()"
        var s = ""
        for (i in 0 until 60) { Thread.sleep(3000); s = js(sc, state); log("start $i: $s"); if (s.length > 20 && !s.startsWith("\"ERR")) break }
        js(sc, "(()=>{const im=new Image();im.onload=()=>{const k=Math.min(1,1024/Math.max(im.width,im.height));const c=document.createElement('canvas');c.width=Math.round(im.width*k);c.height=Math.round(im.height*k);c.getContext('2d').drawImage(im,0,0,c.width,c.height);setSource(c)};im.src='/local/in.jpg';return 'ok'})()")
        for (i in 0 until 80) { Thread.sleep(3000); s = js(sc, state); log("photo $i: $s"); if (s.contains("| true | false")) break }
        log("pressing TripoSR"); js(sc, "document.getElementById('trRun').click()")
        for (i in 0 until 200) {
            Thread.sleep(3000); s = js(sc, state); log("tripo $i: $s")
            if (s.contains("Done") || s.contains("stopped") || s.contains("Could not") || s.contains("memory")) break
        }
        Thread.sleep(5000); log("final: " + js(sc, state))
        File(ctx.filesDir, "diag.txt").takeIf { it.exists() }?.readLines()?.takeLast(60)?.forEach { log("DIAG $it") }
        sc.close()
    }
}
