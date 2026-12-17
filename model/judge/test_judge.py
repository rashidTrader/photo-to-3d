"""Checks that the judge is fair: the same shape turned, moved, resized and a bit noisy must score high;
a different shape must score low."""
import numpy as np, trimesh, time
from scipy.spatial.transform import Rotation as Rot
import judge as J
def chair():
    parts = [trimesh.creation.box((1, 1, 0.1)).apply_translation((0, 0, 0.5))]
    for x in (-0.45, 0.45):
        for y in (-0.45, 0.45): parts.append(trimesh.creation.box((0.08, 0.08, 1)).apply_translation((x, y, 0)))
    parts.append(trimesh.creation.box((1, 0.1, 0.9)).apply_translation((0, 0.45, 1)))
    return trimesh.util.concatenate(parts)
gt = chair()
rng = np.random.default_rng(3)
def moved(m, noise):
    m = m.copy(); m.apply_transform(trimesh.transformations.random_rotation_matrix(rng.random(3)))
    m.apply_scale(rng.uniform(0.5, 3)); m.apply_translation(rng.normal(size=3)); m.vertices += rng.normal(scale=noise, size=m.vertices.shape)
    return m
cases = {"same, turned+moved": moved(gt, 0.0), "same, noisy": moved(gt, 0.01),
         "chair without backrest": trimesh.util.concatenate(list(gt.split(only_watertight=False))[:5]),
         "box": trimesh.creation.box((1, 1, 1.4)), "ball": trimesh.creation.icosphere(3)}
for name, m in cases.items():
    t = time.time(); r = J.judge(m, gt); print(f"{name:28s} {r}  {time.time()-t:.1f}s")
