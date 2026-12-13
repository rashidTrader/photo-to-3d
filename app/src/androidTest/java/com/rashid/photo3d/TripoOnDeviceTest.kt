package com.rashid.photo3d

import android.app.ActivityManager
import android.content.Context
import android.graphics.BitmapFactory
import android.os.Debug
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Runs the real TripoSR path on an emulator: download the pieces, then photo -> mesh, logging memory at each step. */
@RunWith(AndroidJUnit4::class)
class TripoOnDeviceTest {
    private fun mem(ctx: Context): String {
        val mi = ActivityManager.MemoryInfo(); (ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mi)
        return "pss ${Debug.getPss() / 1024} MB, native ${Debug.getNativeHeapAllocatedSize() shr 20} MB, phone free ${mi.availMem shr 20} MB"
    }

    @Test
    fun downloadAndRun() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val t = TripoSR(ctx)
        if (!t.ready()) t.download { got, total -> if (got == total) Log.i("TRIPOTEST", "downloaded $total") }
        assertTrue("download", t.ready())
        val bmp = InstrumentationRegistry.getInstrumentation().context.assets.open("in.png").use { BitmapFactory.decodeStream(it) }
        val t0 = System.currentTimeMillis(); var peak = 0L
        val mesh = t.run(bmp, 96) { _, pct, text ->
            peak = maxOf(peak, Debug.getPss() / 1024)
            Log.i("TRIPOTEST", "$pct% $text | ${mem(ctx)}")
        }
        Log.i("TRIPOTEST", "RESULT faces ${mesh.nf} verts ${mesh.nv} in ${System.currentTimeMillis() - t0} ms, peak pss $peak MB")
        mesh.writeTo(File(ctx.filesDir, "mesh_test.bin"))
        assertTrue("faces", mesh.nf > 1000)
    }
}
