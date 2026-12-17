"""The judge: how close is a made 3D shape to the true one?

1. Both shapes become surface points, centred, with the largest side scaled to 2 units.
2. A model may hand back the shape turned any way (it only saw one photo), so we try many turns
   (24 axis turns x 12 turns about the up axis) and fine-tune the best few with ICP (turn, shift, size).
3. Scores, after lining up:
   - chamfer: average distance between the two surfaces (lower is better; 0 = identical)
   - f05 / f10: share of surface that is within 0.05 / 0.10 units of the other surface, both ways
     (0.05 = 2.5% of the object's size). 1.0 = perfect.
4. Points: +2 if the shape counts as right (f05 >= PASS_F05), else -1.
"""
import numpy as np, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

PASS_F05 = 0.8   # strict: 80% of the surface within 2.5% of the object's size (same rule as the first baseline)

def points_of(obj, n=20000, seed=0):
    if isinstance(obj, np.ndarray): p = obj.astype(np.float64)
    else:
        m = trimesh.load(obj, force="mesh") if isinstance(obj, str) else obj
        p, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    if len(p) > n: p = p[np.random.default_rng(seed).choice(len(p), n, replace=False)]
    return np.asarray(p, np.float64)

def normalise(p):
    lo, hi = p.min(0), p.max(0)
    return (p - (lo + hi) / 2) * (2 / max(1e-9, (hi - lo).max()))

def _turns():
    cube = Rot.create_group("O").as_matrix()                     # 24 axis turns
    yaw = [Rot.from_euler("z", a, degrees=True).as_matrix() for a in range(0, 360, 30)]
    return [y @ c for c in cube for y in yaw]
TURNS = _turns()

def _chamfer(a, b, tb):
    da, _ = tb.query(a); db, _ = cKDTree(a).query(b)
    return (da.mean() + db.mean()) / 2

def _icp(src, dst, tdst, iters=30):
    """turn + shift + one size factor, moving src onto dst (Umeyama each step)"""
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    for _ in range(iters):
        cur = s * src @ R.T + t
        _, j = tdst.query(cur); q = dst[j]
        mu_p, mu_q = cur.mean(0), q.mean(0); P, Q = cur - mu_p, q - mu_q
        U, S, Vt = np.linalg.svd(Q.T @ P / len(P)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        dR = U @ D @ Vt; ds = np.trace(np.diag(S) @ D) / max(1e-12, (P ** 2).sum() / len(P))
        ds = np.clip(ds, 0.8, 1.25)
        R, s, t = dR @ R, ds * s, ds * (dR @ (t - mu_p)) + mu_q
    return s, R, t

def judge(pred, gt, n=20000, return_points=False):
    P, G = normalise(points_of(pred, n)), normalise(points_of(gt, n, seed=1))
    rng = np.random.default_rng(0)
    ps, gs = P[rng.choice(len(P), 2000, replace=False)], G[rng.choice(len(G), 2000, replace=False)]
    tg = cKDTree(gs)
    cand = sorted(((_chamfer(ps @ T.T, gs, tg), k) for k, T in enumerate(TURNS)))[:4]
    G5 = G[rng.choice(len(G), 5000, replace=False)]; tg5 = cKDTree(G5)
    P5 = P[rng.choice(len(P), 5000, replace=False)]
    best = None
    for _, k in cand:
        s, R, t = _icp(P5 @ TURNS[k].T, G5, tg5)
        c = _chamfer(s * (P5 @ TURNS[k].T) @ R.T + t, G5, tg5)
        if best is None or c < best[0]: best = (c, k, s, R, t)
    _, k, s, R, t = best
    A = s * (P @ TURNS[k].T) @ R.T + t
    da, _ = cKDTree(G).query(A); db, _ = cKDTree(A).query(G)
    def f(tau):
        pr, rc = (da < tau).mean(), (db < tau).mean()
        return 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
    out = dict(chamfer=round(float((da.mean() + db.mean()) / 2), 4), f05=round(float(f(0.05)), 3), f10=round(float(f(0.10)), 3))
    out["pass"] = out["f05"] >= PASS_F05
    out["points"] = 2 if out["pass"] else -1
    return (out, A, G) if return_points else out

if __name__ == "__main__":
    import sys, json
    print(json.dumps(judge(sys.argv[1], sys.argv[2])))
