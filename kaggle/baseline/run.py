"""Kaggle GPU job: make a 3D model from one photo of every benchmark object, judge each one, save scores.
Settings come from the environment-free CONFIG below (the GitHub workflow rewrites it for each experiment)."""
CONFIG = {"name": "mini-turbo-baseline", "model": "mini-turbo", "steps": 5, "octree": 256, "view": 0, "seeds": 1}
import os, sys, json, time, subprocess, urllib.request, tarfile, traceback
def sh(c):
    print("$", c, flush=True); r = subprocess.run(c, shell=True, text=True, capture_output=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("failed: " + c)
W = "/kaggle/working"; T = "/kaggle/tmp"; os.makedirs(T, exist_ok=True)
t_start = time.time()
sh(f"git clone -q --depth 1 https://github.com/Tencent/Hunyuan3D-2 {T}/Hunyuan3D-2")
sh(f"git clone -q --depth 1 https://github.com/rashidTrader/photo-to-3d {T}/p3d")
sh('pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface_hub<0.26" hf_transfer omegaconf einops trimesh '
   'pygltflib pymeshlab xatlas rembg onnxruntime fast-simplification scipy opencv-python-headless accelerate')
sh(f"cd {T}/Hunyuan3D-2 && pip install -q --no-deps -e .")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
urllib.request.urlretrieve("https://github.com/rashidTrader/photo-to-3d/releases/download/bench-v1/bench-v1.tar", f"{T}/bench.tar")
tarfile.open(f"{T}/bench.tar").extractall(T)
sys.path[:0] = [f"{T}/Hunyuan3D-2", f"{T}/p3d/colab", f"{T}/p3d/bench"]
import numpy as np, torch, trimesh
from PIL import Image
import hy_load, judge
from hy3dgen.rembg import BackgroundRemover
print("setup", round(time.time() - t_start), "s", flush=True)

pipe = hy_load.load_shape("cuda")
rembg = BackgroundRemover()
meta = json.load(open(f"{T}/bench-v1/meta.json"))["objects"]

def prepare(img):
    img = img.convert("RGBA")
    if img.getchannel("A").getextrema()[0] == 255:
        img = rembg(img.convert("RGB"))
    a = img.getchannel("A"); box = a.point(lambda v: 255 if v > 20 else 0).getbbox() or (0, 0, img.width, img.height)
    obj = img.crop(box); s = int(max(obj.size) / 0.85)
    sq = Image.new("RGBA", (s, s), (255, 255, 255, 0)); sq.paste(obj, ((s - obj.width) // 2, (s - obj.height) // 2), obj)
    return sq.resize((512, 512), Image.LANCZOS)

results = {}
os.makedirs(f"{W}/meshes", exist_ok=True)
for n, (oid, info) in enumerate(meta.items()):
    t0 = time.time()
    try:
        im = prepare(Image.open(f"{T}/bench-v1/{oid}/view_{CONFIG['view']}.png"))
        with torch.no_grad():
            mesh = pipe(image=im, num_inference_steps=CONFIG["steps"], octree_resolution=CONFIG["octree"], num_chunks=20000,
                        generator=torch.manual_seed(0), output_type="trimesh")[0]
        mesh = hy_load.clean_mesh(mesh, 60000)
        r = judge.judge(judge.surface_points(mesh), np.load(f"{T}/bench-v1/{oid}/gt.npz")["points"])
        mesh.export(f"{W}/meshes/{oid[:16]}.glb")
    except Exception as e:
        traceback.print_exc(); r = {"error": str(e)[:300], "pass": False, "points": -1}
    r.update(group=info["group"], seconds=round(time.time() - t0, 1)); results[oid] = r
    print(n, oid[:12], info["group"], {k: v for k, v in r.items() if k in ("fscore@0.05", "chamfer", "pass", "seconds")}, flush=True)
    torch.cuda.empty_cache()

def summary(group=None):
    rs = [r for r in results.values() if group in (None, r["group"])]
    return {"objects": len(rs), "passed": sum(r["pass"] for r in rs), "accuracy_%": round(100 * sum(r["pass"] for r in rs) / max(1, len(rs)), 1),
            "points": sum(r["points"] for r in rs), "mean_fscore@0.05": round(float(np.mean([r.get("fscore@0.05", 0) for r in rs])), 3)}
out = {"config": CONFIG, "hard": summary("hard"), "normal": summary("normal"), "all": summary(), "minutes": round((time.time() - t_start) / 60, 1), "objects": results}
json.dump(out, open(f"{W}/results.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("config", "hard", "normal", "all", "minutes")}, indent=1))
