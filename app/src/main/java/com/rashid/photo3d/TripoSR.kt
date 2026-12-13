package com.rashid.photo3d

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.FloatBuffer

/**
 * TripoSR (MIT licence, Tripo AI and Stability AI) on the phone.
 * 1. encoder.onnx: 512x512 photo (object on grey) -> triplanes [3, 40, 64, 64]
 * 2. decoder.onnx: features sampled from the three planes [N, 120] -> density and colour [N, 4]
 * 3. density on a grid -> surface (surface nets) -> colours at the surface points
 */
class TripoSR(private val ctx: Context) {
    companion object {
        private const val BASE = "https://github.com/rashidTrader/photo-to-3d/releases/download/models-v2/"
        val FILES = listOf("encoder_q8_opt.onnx", "decoder.onnx")
        var TOTAL_BYTES = 456_255_063L
        const val RADIUS = 0.87f
        const val THRESHOLD = 25f
        private const val C = 40
        private const val P = 64
    }

    private val dir = File(ctx.filesDir, "models").apply { mkdirs() }
    private val env = OrtEnvironment.getEnvironment()
    private var dec: OrtSession? = null

    fun ready() = File(dir, "v3").exists() && FILES.all { File(dir, "$it.ok").exists() && File(dir, it).length() > 0 }

    fun download(progress: (Long, Long) -> Unit) {
        // models from an older version of the app are not reused
        if (!File(dir, "v3").exists()) dir.listFiles()?.forEach { it.delete() }
        // sizes first, so the progress bar is honest
        val sizes = FILES.map { name -> if (File(dir, "$name.ok").exists()) File(dir, name).length() else headSize(BASE + name) }
        val total = sizes.sum().coerceAtLeast(1); TOTAL_BYTES = total
        var done = 0L
        FILES.forEachIndexed { i, name ->
            val out = File(dir, name); val ok = File(dir, "$name.ok")
            if (ok.exists() && out.length() > 0) { done += out.length(); progress(done, total); return@forEachIndexed }
            val part = File(dir, "$name.part"); part.delete()
            val c = open(BASE + name)
            c.inputStream.use { inp ->
                part.outputStream().use { o ->
                    val buf = ByteArray(1 shl 16); var last = 0L
                    while (true) {
                        val n = inp.read(buf); if (n < 0) break
                        o.write(buf, 0, n); done += n
                        if (done - last > 2_000_000) { last = done; progress(done, total) }
                    }
                }
            }
            if (sizes[i] > 0 && part.length() != sizes[i]) throw IllegalStateException("$name incomplete, try again")
            out.delete(); part.renameTo(out); ok.writeText("ok")
            progress(done, total)
        }
        File(dir, "v3").writeText("ok")
    }

    private fun open(u: String): HttpURLConnection {
        var url = URL(u)
        repeat(6) {
            val c = url.openConnection() as HttpURLConnection
            c.instanceFollowRedirects = false; c.connectTimeout = 20000; c.readTimeout = 60000
            val code = c.responseCode
            if (code in 300..399) { url = URL(url, c.getHeaderField("Location")); c.disconnect() }
            else if (code == 200) return c
            else throw IllegalStateException("HTTP $code for ${u.substringAfterLast('/')}")
        }
        throw IllegalStateException("too many redirects")
    }

    private fun headSize(u: String): Long = runCatching { val c = open(u); val n = c.contentLengthLong; c.disconnect(); n }.getOrDefault(0L)

    fun release() { dec?.close(); dec = null; System.gc() }

    private fun opts(preOptimised: Boolean) = OrtSession.SessionOptions().apply {
        // fewer threads and no memory arena: slower by a little, but the phone keeps much more free memory and stays cooler
        setIntraOpNumThreads(4)
        // the encoder was optimised once on GitHub; optimising again here would briefly need about 2.5 GB
        setOptimizationLevel(if (preOptimised) OrtSession.SessionOptions.OptLevel.NO_OPT else OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setCPUArenaAllocator(false)
        setMemoryPatternOptimization(false)
        setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
    }

    fun run(bmpIn: Bitmap, res: Int, progress: (Int, Int, String) -> Unit): Mesh {
        val bmp = if (bmpIn.width == 512 && bmpIn.height == 512) bmpIn else Bitmap.createScaledBitmap(bmpIn, 512, 512, true)
        // 1. image -> triplanes. The encoder is big, so it is loaded only for this step and freed after.
        progress(1, 5, "Loading TripoSR")
        val px = IntArray(512 * 512); bmp.getPixels(px, 0, 512, 0, 0, 512, 512)
        val img = FloatArray(3 * 512 * 512)
        for (i in px.indices) { val c = px[i]; img[i] = ((c shr 16) and 255) / 255f; img[512 * 512 + i] = ((c shr 8) and 255) / 255f; img[2 * 512 * 512 + i] = (c and 255) / 255f }
        var planes = FloatArray(0)
        env.createSession(File(dir, "encoder_q8_opt.onnx").path, opts(preOptimised = true)).use { enc ->
            progress(1, 15, "Reading the photo (the slow part)")
            OnnxTensor.createTensor(env, FloatBuffer.wrap(img), longArrayOf(1, 3, 512, 512)).use { t ->
                enc.run(mapOf(enc.inputNames.first() to t)).use { r ->
                    val fb = (r[0] as OnnxTensor).floatBuffer
                    planes = FloatArray(fb.remaining()); fb.get(planes)
                }
            }
        }
        System.gc()
        if (dec == null) dec = env.createSession(File(dir, "decoder.onnx").path, opts(preOptimised = false))

        // 2. density on an R^3 grid spanning -1..1 (that is -RADIUS..RADIUS in model units)
        val R = res; val dens = FloatArray(R * R * R)
        val pts = FloatArray(3 * 32768); var n = 0; var filled = 0
        val g = FloatArray(R) { -1f + 2f * it / (R - 1) }
        for (i in 0 until R) {
            for (j in 0 until R) for (k in 0 until R) {
                pts[n * 3] = g[i]; pts[n * 3 + 1] = g[j]; pts[n * 3 + 2] = g[k]; n++
                if (n == 32768) { query(planes, pts, n, dens, filled, null); filled += n; n = 0 }
            }
            if (i % 8 == 0) progress(2, 25 + 50 * i / R, "Building the 3D shape")
        }
        if (n > 0) { query(planes, pts, n, dens, filled, null); filled += n }

        // 3. surface + colours
        progress(3, 80, "Making the surface")
        val mesh = SurfaceNets.build(dens, R, THRESHOLD) ?: throw IllegalStateException("TripoSR found no object in this photo. Try a clearer photo with one object.")
        progress(4, 90, "Painting colours")
        val col = FloatArray(mesh.nv * 4)
        var s = 0
        while (s < mesh.nv) {
            val m = minOf(32768, mesh.nv - s)
            System.arraycopy(mesh.pos, s * 3, pts, 0, m * 3)
            query(planes, pts, m, null, 0, col, s)
            s += m
        }
        for (v in 0 until mesh.nv) for (c in 0 until 3) mesh.col[v * 3 + c] = col[v * 4 + 1 + c]
        for (i in mesh.pos.indices) mesh.pos[i] *= RADIUS
        progress(5, 100, "Done")
        return mesh
    }

    /** Sample the three planes (bilinear, like grid_sample with align_corners=false) and run the decoder. */
    private fun query(planes: FloatArray, pts: FloatArray, n: Int, densOut: FloatArray?, densAt: Int, colOut: FloatArray?, colAt: Int = 0) {
        val feat = FloatArray(n * 120)
        val hw = P * P
        for (q in 0 until n) {
            val x = pts[q * 3]; val y = pts[q * 3 + 1]; val z = pts[q * 3 + 2]
            for (pl in 0 until 3) {
                val u = if (pl == 2) y else x
                val v = if (pl == 0) y else z
                val fx = ((u + 1f) * P - 1f) / 2f; val fy = ((v + 1f) * P - 1f) / 2f
                val x0 = Math.floor(fx.toDouble()).toInt(); val y0 = Math.floor(fy.toDouble()).toInt()
                val ax = fx - x0; val ay = fy - y0
                val base = pl * C * hw; val o = q * 120 + pl * C
                for (t in 0 until 4) {
                    val xi = x0 + (t and 1); val yi = y0 + (t shr 1)
                    if (xi < 0 || yi < 0 || xi >= P || yi >= P) continue
                    val w = (if (t and 1 == 1) ax else 1f - ax) * (if (t shr 1 == 1) ay else 1f - ay)
                    if (w == 0f) continue
                    var idx = base + yi * P + xi
                    for (c in 0 until C) { feat[o + c] += planes[idx] * w; idx += hw }
                }
            }
        }
        val d = dec!!
        OnnxTensor.createTensor(env, FloatBuffer.wrap(feat), longArrayOf(n.toLong(), 120)).use { t ->
            d.run(mapOf(d.inputNames.first() to t)).use { r ->
                val fb = (r[0] as OnnxTensor).floatBuffer
                if (densOut != null) for (q in 0 until n) densOut[densAt + q] = fb.get(q * 4)
                if (colOut != null) fb.get(colOut, colAt * 4, n * 4)
            }
        }
    }
}

class Mesh(val nv: Int, val nf: Int, val pos: FloatArray, val col: FloatArray, val idx: IntArray) {
    /** int32 nv, int32 nf, float32 pos[nv*3], float32 col[nv*3], uint32 idx[nf*3], little endian */
    fun writeTo(f: File) {
        val bb = java.nio.ByteBuffer.allocate(8 + nv * 24 + nf * 12).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        bb.putInt(nv); bb.putInt(nf)
        for (v in 0 until nv * 3) bb.putFloat(pos[v])
        for (v in 0 until nv * 3) bb.putFloat(col[v])
        for (v in 0 until nf * 3) bb.putInt(idx[v])
        f.writeBytes(bb.array())
    }
}

/** Surface nets: one vertex per cell the surface passes through, one quad per grid edge it crosses. */
object SurfaceNets {
    fun build(d: FloatArray, R: Int, iso: Float): Mesh? {
        val Rc = R - 1
        val cellV = IntArray(Rc * Rc * Rc) { -1 }
        val pos = FloatList(); var nv = 0
        fun at(i: Int, j: Int, k: Int) = d[(i * R + j) * R + k]
        val cx = FloatArray(8)
        for (i in 0 until Rc) for (j in 0 until Rc) for (k in 0 until Rc) {
            var mask = 0
            for (c in 0 until 8) { val v = at(i + (c and 1), j + ((c shr 1) and 1), k + ((c shr 2) and 1)); cx[c] = v; if (v > iso) mask = mask or (1 shl c) }
            if (mask == 0 || mask == 255) continue
            var sx = 0f; var sy = 0f; var sz = 0f; var cnt = 0
            for (e in EDGES) {
                val a = e[0]; val b = e[1]
                val ina = cx[a] > iso; val inb = cx[b] > iso
                if (ina == inb) continue
                val t = (iso - cx[a]) / (cx[b] - cx[a])
                sx += (a and 1) + t * ((b and 1) - (a and 1))
                sy += ((a shr 1) and 1) + t * (((b shr 1) and 1) - ((a shr 1) and 1))
                sz += ((a shr 2) and 1) + t * (((b shr 2) and 1) - ((a shr 2) and 1))
                cnt++
            }
            val s = 2f / (R - 1)
            pos.add(-1f + (i + sx / cnt) * s); pos.add(-1f + (j + sy / cnt) * s); pos.add(-1f + (k + sz / cnt) * s)
            cellV[(i * Rc + j) * Rc + k] = nv++
        }
        if (nv == 0) return null
        val idx = IntList()
        fun cv(i: Int, j: Int, k: Int) = cellV[(i * Rc + j) * Rc + k]
        fun quad(a: Int, b: Int, c: Int, e: Int, flip: Boolean) {
            if (a < 0 || b < 0 || c < 0 || e < 0) return
            if (!flip) { idx.add(a); idx.add(b); idx.add(c); idx.add(a); idx.add(c); idx.add(e) }
            else { idx.add(a); idx.add(c); idx.add(b); idx.add(a); idx.add(e); idx.add(c) }
        }
        for (i in 0 until R) for (j in 0 until R) for (k in 0 until R) {
            val inside = at(i, j, k) > iso
            // edge along x: shared by cells around it in the (y, z) plane
            if (i < R - 1 && j > 0 && k > 0 && j < Rc && k < Rc && (at(i + 1, j, k) > iso) != inside)
                quad(cv(i, j - 1, k - 1), cv(i, j, k - 1), cv(i, j, k), cv(i, j - 1, k), !inside)
            // edge along y: cells around it in the (z, x) plane
            if (j < R - 1 && i > 0 && k > 0 && i < Rc && k < Rc && (at(i, j + 1, k) > iso) != inside)
                quad(cv(i - 1, j, k - 1), cv(i - 1, j, k), cv(i, j, k), cv(i, j, k - 1), !inside)
            // edge along z: cells around it in the (x, y) plane
            if (k < R - 1 && i > 0 && j > 0 && i < Rc && j < Rc && (at(i, j, k + 1) > iso) != inside)
                quad(cv(i - 1, j - 1, k), cv(i, j - 1, k), cv(i, j, k), cv(i - 1, j, k), !inside)
        }
        val ia = idx.toArray()
        return Mesh(nv, ia.size / 3, pos.toArray(), FloatArray(nv * 3), ia)
    }

    private val EDGES = arrayOf(
        intArrayOf(0, 1), intArrayOf(2, 3), intArrayOf(4, 5), intArrayOf(6, 7),
        intArrayOf(0, 2), intArrayOf(1, 3), intArrayOf(4, 6), intArrayOf(5, 7),
        intArrayOf(0, 4), intArrayOf(1, 5), intArrayOf(2, 6), intArrayOf(3, 7)
    )
}

class FloatList { var a = FloatArray(1 shl 16); var n = 0
    fun add(v: Float) { if (n == a.size) a = a.copyOf(n * 2); a[n++] = v }
    fun toArray() = a.copyOf(n) }
class IntList { var a = IntArray(1 shl 16); var n = 0
    fun add(v: Int) { if (n == a.size) a = a.copyOf(n * 2); a[n++] = v }
    fun toArray() = a.copyOf(n) }
