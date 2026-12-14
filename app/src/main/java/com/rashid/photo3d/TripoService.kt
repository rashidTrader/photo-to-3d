package com.rashid.photo3d

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.pm.ServiceInfo
import android.os.Build
import android.content.Intent
import android.graphics.BitmapFactory
import android.os.IBinder
import android.os.Process
import org.json.JSONObject
import java.io.File

/**
 * Runs TripoSR in its own process (":tripo"). If the phone runs out of memory, Android stops only this
 * process; the app stays open and reports it. The process exits after each run so all its memory is returned.
 */
class TripoService : Service() {
    companion object { const val ACTION = "com.rashid.photo3d.TRIPO" }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun send(o: JSONObject) = sendBroadcast(Intent(ACTION).setPackage(packageName).putExtra("json", o.toString()))

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val png = intent?.getStringExtra("png") ?: return START_NOT_STICKY
        val res = intent.getIntExtra("res", 96)
        val last = File(filesDir, "tripo_last.txt")
        // a foreground service with a notification: phones like Vivo do not stop it for using a lot of CPU
        runCatching {
            val nm = getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(NotificationChannel("tripo", "Making 3D", NotificationManager.IMPORTANCE_LOW))
            val n = Notification.Builder(this, "tripo").setSmallIcon(R.drawable.ic_app)
                .setContentTitle("Making your 3D model").setContentText("TripoSR is working…").setOngoing(true).build()
            if (Build.VERSION.SDK_INT >= 34) startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE) else startForeground(1, n)
            Diag.log(this, "TripoSR foreground service on")
        }.onFailure { Diag.log(this, "foreground service refused: $it") }
        Thread {
            val beat = Thread {
                try { while (true) { send(JSONObject().put("type", "beat")); Thread.sleep(2000) } } catch (_: InterruptedException) {}
            }.apply { isDaemon = true; start() }
            // low priority: the phone and the app stay responsive; ONNX Runtime's threads inherit this
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
            try {
                last.writeText("started")
                val bmp = BitmapFactory.decodeFile(png) ?: throw IllegalStateException("Could not read the photo")
                val t0 = System.currentTimeMillis()
                val mesh = TripoSR(this).run(bmp, res) { stage, pct, text ->
                    last.writeText(text); Diag.log(this, "TripoSR: $text")
                    send(JSONObject().put("type", "progress").put("stage", stage).put("pct", pct).put("text", text))
                }
                mesh.writeTo(File(filesDir, "mesh.bin"))
                last.writeText("done"); Diag.log(this, "TripoSR finished, ${mesh.nf} triangles")
                send(JSONObject().put("type", "done").put("file", "/local/mesh.bin").put("nv", mesh.nv).put("nf", mesh.nf)
                    .put("ms", System.currentTimeMillis() - t0))
            } catch (e: OutOfMemoryError) {
                last.writeText("done")
                send(JSONObject().put("type", "error").put("msg", "Not enough memory. Close other apps and try Fast."))
            } catch (e: Throwable) {
                last.writeText("done"); Diag.log(this, "TripoSR error: $e")
                send(JSONObject().put("type", "error").put("msg", e.message ?: e.toString()))
            } finally {
                beat.interrupt()
                stopSelf()
                Thread.sleep(300)
                Process.killProcess(Process.myPid())
            }
        }.start()
        return START_NOT_STICKY
    }
}
