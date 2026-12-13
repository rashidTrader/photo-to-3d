package com.rashid.photo3d

import android.app.ActivityManager
import android.app.Application
import android.content.Context
import android.os.Debug
import android.os.Process
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** A small step log shared by all of the app's processes, so after a crash the app can show what it was doing. */
object Diag {
    private val fmt = SimpleDateFormat("HH:mm:ss", Locale.US)
    fun file(c: Context) = File(c.filesDir, "diag.txt")

    @Synchronized fun log(c: Context, msg: String) {
        try {
            val am = c.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val mi = ActivityManager.MemoryInfo(); am.getMemoryInfo(mi)
            val own = Debug.getPss() / 1024
            val proc = if (Application.getProcessName().endsWith(":tripo")) "tripo" else "app"
            val f = file(c)
            val lines = (if (f.exists()) f.readLines() else emptyList()).takeLast(250).toMutableList()
            lines += "${fmt.format(Date())} [$proc ${own}MB, phone free ${mi.availMem / 1_000_000}MB${if (mi.lowMemory) " LOW" else ""}] $msg"
            f.writeText(lines.joinToString("\n"))
        } catch (_: Throwable) {}
    }
}

class App : Application() {
    override fun onCreate() {
        super.onCreate()
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            Diag.log(this, "CRASH in ${Process.myPid()}: ${e.stackTraceToString().take(1500)}")
            prev?.uncaughtException(t, e)
        }
    }
}
