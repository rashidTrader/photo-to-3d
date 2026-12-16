"""Build our benchmark from the HY3D-Bench test split (chunk_1263): pick the hardest shapes, keep for each
a few photos and 50k points on the true surface.
Output folder bench-v1/: meta.json, and per object <id>/gt.npz (points, normals) and <id>/view_<k>.png."""
import io, json, os, tarfile, urllib.request, numpy as np, trimesh
from PIL import Image

B = "https://huggingface.co/datasets/tencent/HY3D-Bench/resolve/main/full/test"
OUT = "bench-v1"; os.makedirs(OUT, exist_ok=True)
N_HARD, N_OTHER, N_VIEWS = int(os.environ.get("N_HARD", 40)), int(os.environ.get("N_OTHER", 20)), 4
rng = np.random.default_rng(0)


def stream(url):
    req = urllib.request.Request(url, headers={"User-Agent": "bench"})
    return tarfile.open(fileobj=urllib.request.urlopen(req, timeout=300), mode="r|gz")


def normalise(v):
    """centre the box on 0 and scale its longest side to 2 (coordinates in -1..1)"""
    c = (v.max(0) + v.min(0)) / 2; s = (v.max(0) - v.min(0)).max() / 2
    return (v - c) / s


def hardness(mesh):
    """How hard a shape is to make from one photo: holes/handles (genus), how much surface it has for its
    volume (thin, spread-out parts), and how little of its box it fills (branches, arms, gaps)."""
    v = normalise(np.asarray(mesh.vertices)); m = trimesh.Trimesh(v, mesh.faces, process=True)
    m.merge_vertices()            # the files repeat points along seams; merged, the closed shapes count as closed
    parts = m.split(only_watertight=False)
    genus = sum(max(0, round(1 - p.euler_number / 2)) for p in parts if p.is_watertight)
    vol = sum(abs(p.volume) for p in parts) or m.convex_hull.volume
    spread = m.area / max(vol, 1e-6) ** (2 / 3)              # a ball is ~4.8, a thin or branchy shape much more
    fill = vol / max(m.convex_hull.volume, 1e-6)             # 1 for convex, small for branchy / hollow
    return {"genus": int(genus), "spread": float(spread), "fill": float(min(fill, 1.0)), "parts": len(parts), "faces": int(len(m.faces))}


# 1) every shape in the chunk: how hard is it, plus points on its true surface
gt, stats = {}, {}
tf = stream(f"{B}/water_tight_meshes/chunk_1263.tar.gz")
for m in tf:
    if not m.name.endswith(".ply"): continue
    oid = os.path.basename(m.name)[:-4]
    try:
        mesh = trimesh.load(io.BytesIO(tf.extractfile(m).read()), file_type="ply", force="mesh")
        stats[oid] = hardness(mesh)
        v = normalise(np.asarray(mesh.vertices)); mm = trimesh.Trimesh(v, mesh.faces, process=False)
        pts, fi = trimesh.sample.sample_surface(mm, 50000, seed=0)
        gt[oid] = (pts.astype(np.float32), mm.face_normals[fi].astype(np.float32))
    except Exception as e:
        print("skip", oid, e)
print("shapes:", len(stats), flush=True)

# 2) pick: the hardest by a combined rank, plus some ordinary ones for comparison
ids = list(stats)
def rank(key, reverse):
    order = sorted(ids, key=lambda i: stats[i][key], reverse=reverse); return {i: r for r, i in enumerate(order)}
r1, r2, r3, r4 = rank("genus", True), rank("spread", True), rank("fill", False), rank("parts", True)
score = {i: (r1[i] + r2[i] + 1.5 * r3[i] + 0.5 * r4[i]) / 4 for i in ids}
by_hard = sorted(ids, key=lambda i: score[i])
hard = by_hard[:N_HARD]
rest = by_hard[N_HARD:]; other = list(rng.choice(rest, size=min(N_OTHER, len(rest)), replace=False))
chosen = {i: "hard" for i in hard} | {i: "normal" for i in other}

# 3) photos of the chosen objects: look inside the render files, keep a few views per object
shown = False
tf = stream(f"{B}/images/chunk_1263.tar.gz")
have = {}
for m in tf:
    base = os.path.basename(m.name)
    if not base.endswith("_vc_render.npz"): continue
    oid = base[: -len("_vc_render.npz")]
    if oid not in chosen: continue
    z = np.load(io.BytesIO(tf.extractfile(m).read()), allow_pickle=True)
    # inside: 000.png ... 035.png (36 views, stored as PNG bytes), *_camnorm.png, transforms.json, normalize.json
    names = sorted(k for k in z.files if k.endswith(".png") and "camnorm" not in k)
    if not shown: print("views per object:", len(names), names[:3], flush=True); shown = True
    if not names: print("no images in", oid); continue
    d = os.path.join(OUT, oid); os.makedirs(d, exist_ok=True)
    pick = np.linspace(0, len(names) - 1, N_VIEWS + 1)[:-1].round().astype(int)   # evenly around the object
    for k, j in enumerate(pick):
        Image.open(io.BytesIO(z[names[j]].tobytes())).save(f"{d}/view_{k}.png")
    cams = {}
    for k in ("transforms.json", "normalize.json"):
        if k in z.files:
            try: cams[k] = json.loads(z[k].tobytes().decode("utf-8", "ignore").rstrip("\x00"))
            except Exception as e: cams[k] = f"unreadable: {e}"
    with open(f"{d}/cameras.json", "w") as f: json.dump({"views": [names[j] for j in pick], **cams}, f)
    np.savez_compressed(f"{d}/gt.npz", points=gt[oid][0], normals=gt[oid][1])
    have[oid] = {"group": chosen[oid], **stats[oid], "views_used": [names[j] for j in pick], "n_views": len(names)}
    if len(have) == len(chosen): break

json.dump({"source": "HY3D-Bench full/test chunk_1263", "objects": have}, open(f"{OUT}/meta.json", "w"), indent=1)
print("objects with photos:", len(have), "hard:", sum(v["group"] == "hard" for v in have.values()))
for oid, v in list(have.items()):
    print(oid[:12], v["group"], {k: round(v[k], 2) if isinstance(v[k], float) else v[k] for k in ("genus", "spread", "fill", "parts")})
