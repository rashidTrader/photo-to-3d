"""Round 1 on Kaggle (2 x T4): the same 99 hard benchmark photos through three Hunyuan3D shape models,
to see how much a bigger model helps. Writes /kaggle/working/out/<model>/<uid>.glb and times.json."""
import os, sys, subprocess, json, time, zipfile, urllib.request, multiprocessing as mp
LIMIT = int(os.environ.get("BENCH_LIMIT", "0")) or None   # objects per model (smoke test: 2)
BUDGET_MIN = float(os.environ.get("BENCH_BUDGET_MIN", "300"))  # stop taking new objects after this
W = "/kaggle/working"; T = "/kaggle/tmp"; OUT = f"{W}/out"; os.makedirs(OUT, exist_ok=True); os.makedirs(T, exist_ok=True)
MODELS = [  # name, package, repo, subfolder, safetensors, steps, octree, flashvdm
    ("mini-turbo", "hy3dgen", "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo", True, 5, 256, True),
    ("v2-turbo", "hy3dgen", "tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0-turbo", True, 5, 256, True),
    ("v2.1", "hy3dshape", "tencent/Hunyuan3D-2.1", "hunyuan3d-dit-v2-1", False, 30, 320, False),
]
if os.environ.get("BENCH_MODELS"): MODELS = [tuple(m) for m in json.loads(os.environ["BENCH_MODELS"])]
def sh(c): print("$", c, flush=True); subprocess.run(c, shell=True, check=True)

def setup():
    sh(f"git clone -q --depth 1 https://github.com/Tencent/Hunyuan3D-2 {T}/Hunyuan3D-2 || true")
    sh(f"git clone -q --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 {T}/Hunyuan3D-2.1 || true")
    sh('pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface_hub<0.26" hf_transfer omegaconf einops trimesh '
       'pymeshlab opencv-python-headless accelerate rembg onnxruntime fast-simplification scipy xatlas pytorch-lightning')
    sh(f"pip install -q --no-deps -e {T}/Hunyuan3D-2")
    urllib.request.urlretrieve("https://raw.githubusercontent.com/rashidTrader/photo-to-3d/main/colab/hy_load.py", f"{T}/hy_load.py")
    urllib.request.urlretrieve("https://github.com/rashidTrader/photo-to-3d/releases/download/bench-v1/bench-v1.zip", f"{T}/bench.zip")
    zipfile.ZipFile(f"{T}/bench.zip").extractall(f"{T}/bench")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import snapshot_download
    for m in MODELS:
        snapshot_download(m[2], allow_patterns=[f"{m[3]}/*"]); print("downloaded", m[2], m[3], flush=True)

def prepare(img):
    from PIL import Image
    img = img.convert("RGBA"); a = img.getchannel("A")
    box = a.point(lambda v: 255 if v > 20 else 0).getbbox() or (0, 0, img.width, img.height)
    obj = img.crop(box); s = int(max(obj.size) / 0.85)
    sq = Image.new("RGBA", (s, s), (255, 255, 255, 0)); sq.paste(obj, ((s - obj.width) // 2, (s - obj.height) // 2), obj)
    return sq.resize((512, 512), Image.LANCZOS)

def worker(gpu, cfg, uids, q, t_start):
    global T_START; T_START = t_start
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu); os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    name, pkg, repo, sub, st, steps, octree, fvdm = cfg[:8]; seed = cfg[8] if len(cfg) > 8 else 0
    sys.path[:0] = [f"{T}/Hunyuan3D-2.1/hy3dshape" if pkg == "hy3dshape" else f"{T}/Hunyuan3D-2", T]
    try:
        import torch, hy_load, importlib
        from PIL import Image
        mod = "hy3dgen.shapegen.pipelines" if pkg == "hy3dgen" else "hy3dshape.pipelines"
        cls = importlib.import_module(mod).Hunyuan3DDiTFlowMatchingPipeline
        pipe = hy_load.load_shape("cuda", repo, sub, st, cls)
    except Exception as e:
        import traceback; traceback.print_exc()
        for uid in uids: q.put((name, uid, 0, "load failed: " + repr(e)[:200]))
        return
    if fvdm:
        try: pipe.enable_flashvdm(topk_mode="merge")
        except Exception as e: print("no flashvdm", e)
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    for uid in uids:
        t = time.time()
        if (time.time() - T_START) / 60 > BUDGET_MIN:
            q.put((name, uid, 0, "skipped: time budget")); continue
        try:
            im = prepare(Image.open(f"{T}/bench/{uid}/input.png"))
            with torch.no_grad():
                mesh = pipe(image=im, num_inference_steps=steps, octree_resolution=octree, num_chunks=20000,
                            generator=torch.manual_seed(seed), output_type="trimesh")[0]
            mesh = hy_load.clean_mesh(mesh, 60000); mesh.export(f"{OUT}/{name}/{uid}.glb")
            q.put((name, uid, round(time.time() - t, 1), None))
        except Exception as e:
            q.put((name, uid, round(time.time() - t, 1), repr(e)[:300]))
        torch.cuda.empty_cache()
        print(f"{name} gpu{gpu} {uid[:10]} {time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    setup()
    import torch
    uids = [e["uid"] for e in json.load(open(f"{T}/bench/index.json"))][:LIMIT]
    n = max(1, torch.cuda.device_count()); ctx = mp.get_context("spawn"); times = {}; t00 = time.time()
    for cfg in MODELS:
        q = ctx.Queue(); t0 = time.time()
        mu = [u for u in uids if u in cfg[9]] if len(cfg) > 9 and cfg[9] else uids
        ps = [ctx.Process(target=worker, args=(g, cfg, mu[g::n], q, t00)) for g in range(n)]
        [p.start() for p in ps]
        times[cfg[0]] = {}
        import queue
        while len(times[cfg[0]]) < len(mu):
            try:
                name, uid, sec, err = q.get(timeout=60)
            except queue.Empty:
                if not any(p.is_alive() for p in ps):   # a worker died (crash / out of memory): do not wait forever
                    print(f"== {cfg[0]}: workers stopped early, {len(times[cfg[0]])} done", flush=True); break
                continue
            times[name][uid] = {"sec": sec, "error": err}
            json.dump(times, open(f"{OUT}/times.json", "w"))
        [p.join(timeout=30) for p in ps]
        print(f"== {cfg[0]} done in {(time.time()-t0)/60:.1f} min", flush=True)
    print("all done", round((time.time() - t00) / 60, 1), "min")
