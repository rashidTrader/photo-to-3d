"""Score a model's outputs on the benchmark with the judge; write results.json, a summary and a picture sheet.
usage: python run_eval.py <bench dir> <outputs dir> <model name> <result dir>"""
import json, os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); import judge as J
bench, outs, name, res = sys.argv[1:5]; os.makedirs(res, exist_ok=True)
times_file = sys.argv[5] if len(sys.argv) > 5 else f'{outs}/times.json'
index = json.load(open(f"{bench}/index.json")); times = {}
if os.path.exists(times_file):
    tj = json.load(open(times_file)); times = tj.get(name, tj.get("items", {}))
rows, tiles = [], []
def splat(P, R, col):
    """quick picture of points from one side"""
    img = np.full((160, 160, 3), 255, np.uint8); Q = P @ R.T; o = np.argsort(Q[:, 2])
    xy = np.clip((Q[o, :2] * np.array([1, -1]) * 70 + 80).astype(int), 0, 159)
    shade = (0.45 + 0.55 * (Q[o, 2] - Q[:, 2].min()) / max(1e-6, np.ptp(Q[:, 2])))[:, None]
    img[xy[:, 1], xy[:, 0]] = (np.array(col) * shade).astype(np.uint8); return img
from scipy.spatial.transform import Rotation as Rot
views = [Rot.from_euler("xz", [-70, a], degrees=True).as_matrix() for a in (30, 150)]
for k, e in enumerate(index):
    uid = e["uid"]; p = f"{outs}/{uid}.glb"
    gt = np.load(f"{bench}/{uid}/gt_points.npy").astype(np.float64)
    if os.path.exists(p):
        r, A, G = J.judge(p, gt, return_points=True)
    else:
        r, A, G = dict(chamfer=None, f05=0.0, f10=0.0, **{"pass": False}, points=-1), None, J.normalise(gt)
    r.update(uid=uid, category=e["category"], complexity=e["complexity"], error=(times.get(uid) or {}).get("error"), sec=(times.get(uid) or {}).get("sec"))
    rows.append(r); print(k, uid[:10], r["f05"], r["points"], e["category"][:40], flush=True)
    if k < 40:
        im = cv2.cvtColor(cv2.imread(f"{bench}/{uid}/input.png", cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        a = im[..., 3:4] / 255.0; photo = cv2.resize((im[..., :3] * a + 255 * (1 - a)).astype(np.uint8), (160, 160))
        g = [splat(G[::4], R, (40, 120, 220)) for R in views]
        m = [splat(A[::4], R, (220, 80, 40)) if A is not None else np.full((160, 160, 3), 230, np.uint8) for R in views]
        tile = np.hstack([photo] + g + m)
        cv2.putText(tile, f"{k} f05 {r['f05']:.2f} {'+2' if r['pass'] else '-1'}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 150, 0) if r["pass"] else (200, 0, 0), 1)
        tiles.append(tile)
f05 = np.array([r["f05"] for r in rows]); passed = sum(r["pass"] for r in rows)
summary = dict(model=name, objects=len(rows), passed=int(passed), accuracy_pct=round(100 * passed / len(rows), 1),
               points=int(sum(r["points"] for r in rows)), max_points=2 * len(rows), mean_f05=round(float(f05.mean()), 3),
               mean_f10=round(float(np.mean([r["f10"] for r in rows])), 3),
               mean_chamfer=round(float(np.mean([r["chamfer"] for r in rows if r["chamfer"] is not None])), 4),
               failed_to_make=sum(1 for r in rows if r["chamfer"] is None), pass_rule=f"f05 >= {J.PASS_F05}")
json.dump({"summary": summary, "items": rows}, open(f"{res}/results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
if tiles:
    cv2.imwrite(f"{res}/sheet.jpg", cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
