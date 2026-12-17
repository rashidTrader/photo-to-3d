"""Pick the best of several candidate 3D shapes for one photo, WITHOUT the true shape (so it works for a
user's photo too). Score = how well the shape's outline, seen from the best angle, covers the photo's outline
(IoU 0..1). The camera of a user's photo is unknown, so every turn is tried and the shape is fitted to the
outline's box. Higher is better."""
import numpy as np, cv2, trimesh
from scipy.spatial.transform import Rotation as Rot
S = 128
_TURNS = [y @ c for c in Rot.create_group("O").as_matrix() for y in [Rot.from_euler("z", a, degrees=True).as_matrix() for a in range(0, 360, 30)]]

def photo_mask(rgba):
    a = np.asarray(rgba.convert("RGBA"))[..., 3] > 127
    ys, xs = np.nonzero(a); box = xs.min(), ys.min(), xs.max(), ys.max()
    side = max(box[2] - box[0], box[3] - box[1]) * 1.1; cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    M = np.float32([[S / side, 0, S / 2 - cx * S / side], [0, S / side, S / 2 - cy * S / side]])
    m = cv2.warpAffine(a.astype(np.uint8), M, (S, S), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(m); return m, (xs.min(), ys.min(), xs.max(), ys.max())

def outline_score(mesh, rgba, max_faces=6000):
    if isinstance(mesh, str): mesh = trimesh.load(mesh, force="mesh")
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
    V = np.asarray(mesh.vertices); V = V - V.mean(0); F = np.asarray(mesh.faces)
    mask, box = photo_mask(rgba); best = 0.0
    bw, bh = box[2] - box[0] + 1, box[3] - box[1] + 1
    for T in _TURNS:
        P = V @ T.T; u, v = P[:, 0], -P[:, 1]          # look along the 3rd axis
        su, sv = bw / max(1e-6, np.ptp(u)), bh / max(1e-6, np.ptp(v))
        if max(su, sv) / min(su, sv) > 1.6: continue     # outline shape far off: skip
        s = (su + sv) / 2
        x = (u - u.min()) * s + box[0]; y = (v - v.min()) * s + box[1]
        m = np.zeros((S, S), np.uint8)
        cv2.fillPoly(m, list(np.round(np.stack([x, y], 1)[F]).astype(np.int32)), 1)
        iou = (m & mask).sum() / max(1, (m | mask).sum())
        best = max(best, iou)
    return float(best)

def pick(candidates, rgba):
    """candidates: {name: mesh or path}; returns (best name, {name: score})"""
    sc = {k: outline_score(m, rgba) for k, m in candidates.items()}
    return max(sc, key=sc.get), sc
