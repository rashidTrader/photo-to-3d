package com.rashid.photo3d

import org.junit.Assert.assertTrue
import org.junit.Test

class SurfaceNetsTest {
    @Test fun sphereIsClosedAndFacesOutward() {
        val R = 48
        val d = FloatArray(R * R * R)
        for (i in 0 until R) for (j in 0 until R) for (k in 0 until R) {
            val x = -1f + 2f * i / (R - 1); val y = -1f + 2f * j / (R - 1); val z = -1f + 2f * k / (R - 1)
            d[(i * R + j) * R + k] = 50f * (1f - (x * x + y * y + z * z) / 0.36f)   // > 25 inside radius ~0.42
        }
        val m = SurfaceNets.build(d, R, 25f)!!
        assertTrue(m.nf > 500)
        // signed volume > 0 means triangles face outward
        var vol = 0.0
        for (f in 0 until m.nf) {
            val a = m.idx[f * 3]; val b = m.idx[f * 3 + 1]; val c = m.idx[f * 3 + 2]
            val ax = m.pos[a * 3].toDouble(); val ay = m.pos[a * 3 + 1].toDouble(); val az = m.pos[a * 3 + 2].toDouble()
            val bx = m.pos[b * 3].toDouble(); val by = m.pos[b * 3 + 1].toDouble(); val bz = m.pos[b * 3 + 2].toDouble()
            val cx = m.pos[c * 3].toDouble(); val cy = m.pos[c * 3 + 1].toDouble(); val cz = m.pos[c * 3 + 2].toDouble()
            vol += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6
        }
        val expect = 4.0 / 3 * Math.PI * Math.pow(Math.sqrt(0.18), 3.0)
        println("faces=${m.nf} volume=$vol expected=$expect")
        assertTrue("volume $vol vs $expect", vol > expect * 0.85 && vol < expect * 1.15)
        // every edge shared by exactly two triangles (closed surface)
        val edges = HashMap<Long, Int>()
        for (f in 0 until m.nf) for (e in 0 until 3) {
            val a = m.idx[f * 3 + e]; val b = m.idx[f * 3 + (e + 1) % 3]
            val key = minOf(a, b).toLong() * 1_000_000 + maxOf(a, b)
            edges[key] = (edges[key] ?: 0) + 1
        }
        assertTrue(edges.values.all { it == 2 })
    }
}
