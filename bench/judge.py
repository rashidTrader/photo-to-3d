"""The judge: how close is a made 3D model to the true shape?

Both are put in the same box (longest side 2, centred). The made model may face another way, so all 24
right-angle turns are tried and the best is fine-tuned (ICP: small turn, shift and size changes).
Then, with points spread over both surfaces:
  - chamfer: average distance between the two surfaces (smaller is better)
  - fscore@t: share of points closer than t to the other surface, both ways (1.0 = perfect)
A model PASSES if fscore@0.05 >= 0.80: at least 80% of the surface is within 2.5% of the object size (a looser rule let a solid disc pass as a ring).
Points: +2 for a pass, -1 for a fail.  usage: python judge.py made.glb gt.npz
"""
import itertools, json, sys, numpy as np, trimesh
from scipy.spatial import cKDTree

PASS_T, PASS_F = 0.05, 0.80


def normalise(v):
    c = (v.max(0) + v.min(0)) / 2; s = (v.max(0) - v.min(0)).max() / 2
    return (v - c) / max(s, 1e-9)


def surface_points(path_or_mesh, n=50000):
    m = path_or_mesh if isinstance(path_or_mesh, trimesh.Trimesh) else trimesh.load(path_or_mesh, force="mesh")
    m = trimesh.Trimesh(normalise(np.asarray(m.vertices)), m.faces, process=False)
    p, _ = trimesh.sample.sample_surface(m, n, seed=1)
    return p


def rotations24():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)): R[i, j] = s
            if np.linalg.det(R) > 0: out.append(R)
    return out


def chamfer(a, b, ta=None, tb=None):
    ta = ta or cKDTree(a); tb = tb or cKDTree(b)
    d_ab, _ = tb.query(a); d_ba, _ = ta.query(b)
    return d_ab, d_ba


def icp(src, dst_tree, dst, iters=25):
    """fine-tune turn, shift and size of src onto dst"""
    cur = src.copy()
    for _ in range(iters):
        _, idx = dst_tree.query(cur); tgt = dst[idx]
        mc, mt = cur.mean(0), tgt.mean(0); A, B = cur - mc, tgt - mt
        U, S, Vt = np.linalg.svd(A.T @ B); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ D @ U.T; s = (S * np.diag(D)).sum() / max((A ** 2).sum(), 1e-12)
        s = float(np.clip(s, 0.9, 1.1))
        cur = (s * (R @ A.T)).T + mt
    return cur


def judge(made, gt_points, n_eval=20000):
    rng = np.random.default_rng(0)
    g = gt_points[rng.choice(len(gt_points), min(n_eval, len(gt_points)), replace=False)]
    p = made[rng.choice(len(made), min(n_eval, len(made)), replace=False)]
    tg = cKDTree(g)
    # coarse: best of 24 turns on a small sample, then fine-tune the 3 best
    small = p[:: max(1, len(p) // 3000)]
    tries = []
    for R in rotations24():
        q = small @ R.T; d, _ = tg.query(q); tries.append((d.mean(), R))
    tries.sort(key=lambda x: x[0])
    best = None
    for _, R in tries[:3]:
        q = icp(p @ R.T, tg, g)
        d_pg, d_gp = chamfer(q, g, tb=tg)
        cd = (d_pg.mean() + d_gp.mean()) / 2
        if best is None or cd < best[0]: best = (cd, d_pg, d_gp)
    cd, d_pg, d_gp = best
    out = {"chamfer": float(cd)}
    for t in (0.05, 0.1, 0.2):
        prec, rec = (d_pg < t).mean(), (d_gp < t).mean()
        out[f"fscore@{t}"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    out["pass"] = out[f"fscore@{PASS_T}"] >= PASS_F
    out["points"] = 2 if out["pass"] else -1
    return out


if __name__ == "__main__":
    made = surface_points(sys.argv[1]); g = np.load(sys.argv[2])["points"]
    print(json.dumps(judge(made, g), indent=1))
