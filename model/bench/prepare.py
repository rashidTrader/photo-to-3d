"""Build our benchmark from the HY3D-Bench test split: stream the first N objects (no full download),
rank them by how hard their shape is, keep the hardest K, and save for each: the photo the model gets
(the most side-on view), the true surface as points, and a light copy of the true mesh.
Output: bench/ (one folder per object) + bench/index.json + bench/sheet.jpg (all photos, to look at)."""
import tarfile, io, json, os, sys, urllib.request, csv, numpy as np, trimesh
from PIL import Image, ImageDraw
N, K = int(sys.argv[1]), int(sys.argv[2])
OUT = "bench"; os.makedirs(OUT, exist_ok=True)
BASE = "https://huggingface.co/datasets/tencent/HY3D-Bench/resolve/main/full/test/"
cats = {}
try:
    for row in csv.DictReader(io.StringIO(urllib.request.urlopen(
            "https://raw.githubusercontent.com/Tencent-Hunyuan/HY3D-Bench/main/full-level_data/uuid_mapping_full.csv").read().decode())):
        cats[row["uuid"]] = row["category-en"]
except Exception as e:
    print("no categories:", e)

def stream(path):
    r = urllib.request.urlopen(BASE + path)
    with tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            if m.isfile(): yield m.name, t.extractfile(m).read()

def complexity(mesh):
    """0 = simple solid lump, higher = harder: hollow / thin / many arms (low convexity) and lots of surface
    for its volume (thin parts, fine detail)."""
    hull = mesh.convex_hull
    convexity = max(1e-6, mesh.volume) / max(1e-6, hull.volume)
    sph = mesh.area / max(1e-9, (36 * np.pi * max(1e-9, mesh.volume) ** 2) ** (1 / 3))   # 1 for a sphere
    return float((1 - min(1, convexity)) + 0.15 * np.log(sph)), float(convexity), float(sph)

objs = {}
for name, data in stream("water_tight_meshes/chunk_1263.tar.gz"):
    uid = os.path.basename(name).split(".")[0]
    try:
        m = trimesh.load(io.BytesIO(data), file_type="ply", force="mesh", process=False)
        if len(m.faces) < 100: continue
        c, conv, sph = complexity(m)
        light = m.simplify_quadric_decimation(face_count=min(len(m.faces), 30000)) if len(m.faces) > 30000 else m
        pts, _ = trimesh.sample.sample_surface(m, 30000, seed=0)
        objs[uid] = dict(score=c, convexity=conv, sphericity=sph, faces=len(m.faces), mesh=light, pts=pts.astype(np.float32),
                         category=cats.get(uid, "?"))
        print(len(objs), uid[:12], f"complexity {c:.2f} convexity {conv:.2f} surface {sph:.1f}", objs[uid]["category"], flush=True)
    except Exception as e:
        print("skip", uid[:12], e)
    if len(objs) >= N: break

hard = sorted(objs, key=lambda u: -objs[u]["score"])[:K]
need = set(hard); got = {}
for name, data in stream("images/chunk_1263.tar.gz"):
    uid = os.path.basename(name).split("_")[0]
    if uid not in need or uid in got: continue
    z = np.load(io.BytesIO(data), allow_pickle=True)
    frames = json.load(io.BytesIO(z["transforms.json"].tobytes()))["frames"]
    # the photo for the model: the most side-on, normal-lens view (like a person taking a picture)
    def badness(f): return abs(f["elev"]) + (30 if f.get("proj_type") != "persp" else 0) + max(0, f["fov"] - 50)
    i = min(range(len(frames)), key=lambda j: badness(frames[j]))
    d = f"{OUT}/{uid}"; os.makedirs(d, exist_ok=True)
    Image.open(io.BytesIO(z[frames[i]["file_path"]].tobytes())).save(f"{d}/input.png")
    json.dump(frames[i], open(f"{d}/camera.json", "w"))
    got[uid] = i; print("image", len(got), uid[:12], "view", i, "elev", round(frames[i]["elev"]), flush=True)
    if len(got) == len(need): break

index = []
for uid in hard:
    if uid not in got: continue
    o = objs[uid]; d = f"{OUT}/{uid}"
    np.save(f"{d}/gt_points.npy", o["pts"].astype(np.float16))
    o["mesh"].export(f"{d}/gt.glb")
    index.append(dict(uid=uid, category=o["category"], complexity=round(o["score"], 3), convexity=round(o["convexity"], 3),
                      sphericity=round(o["sphericity"], 2), faces=o["faces"]))
json.dump(index, open(f"{OUT}/index.json", "w"), indent=1)
# sheet of all input photos, hardest first
cols = 10; S = 160; rows = (len(index) + cols - 1) // cols
sheet = Image.new("RGB", (cols * S, rows * S), (255, 255, 255)); dr = ImageDraw.Draw(sheet)
for k, e in enumerate(index):
    im = Image.open(f"{OUT}/{e['uid']}/input.png").convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    sheet.paste(Image.alpha_composite(bg, im).convert("RGB").resize((S, S)), ((k % cols) * S, (k // cols) * S))
    dr.text(((k % cols) * S + 3, (k // cols) * S + 2), f"{k} c{e['complexity']:.2f}", fill=(200, 0, 0))
sheet.save(f"{OUT}/sheet.jpg", quality=85)
print("kept", len(index), "objects")
