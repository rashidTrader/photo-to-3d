"""Kaggle job: make a 3D shape for every benchmark photo with Hunyuan3D-2mini (turbo), using both T4 GPUs.
Writes /kaggle/working/out/<uid>.glb and /kaggle/working/out/times.json."""
import os, sys, subprocess, json, time, zipfile, urllib.request, multiprocessing as mp
MODEL = "hunyuan3d-2mini-turbo"
W = "/kaggle/working"; OUT = f"{W}/out"; os.makedirs(OUT, exist_ok=True)
def sh(c): print("$", c, flush=True); subprocess.run(c, shell=True, check=True)

def setup():
    if not os.path.exists("/kaggle/tmp/Hunyuan3D-2"):
        sh("git clone -q --depth 1 https://github.com/Tencent/Hunyuan3D-2 /kaggle/tmp/Hunyuan3D-2")
        sh('pip install -q "transformers==4.46.3" "diffusers==0.31.0" "huggingface_hub<0.26" hf_transfer omegaconf einops trimesh '
           'pymeshlab opencv-python-headless accelerate rembg onnxruntime fast-simplification scipy xatlas')
        sh("pip install -q --no-deps -e /kaggle/tmp/Hunyuan3D-2")
    urllib.request.urlretrieve("https://raw.githubusercontent.com/rashidTrader/photo-to-3d/main/colab/hy_load.py", "/kaggle/tmp/hy_load.py")
    if not os.path.exists("/kaggle/tmp/bench"):
        urllib.request.urlretrieve("https://github.com/rashidTrader/photo-to-3d/releases/download/bench-v1/bench-v1.zip", "/kaggle/tmp/bench.zip")
        zipfile.ZipFile("/kaggle/tmp/bench.zip").extractall("/kaggle/tmp/bench")

def prepare(img):
    from PIL import Image
    img = img.convert("RGBA"); a = img.getchannel("A")
    box = a.point(lambda v: 255 if v > 20 else 0).getbbox() or (0, 0, img.width, img.height)
    obj = img.crop(box); s = int(max(obj.size) / 0.85)
    sq = Image.new("RGBA", (s, s), (255, 255, 255, 0)); sq.paste(obj, ((s - obj.width) // 2, (s - obj.height) // 2), obj)
    return sq.resize((512, 512), Image.LANCZOS)

def worker(gpu, uids, q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu); os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    sys.path[:0] = ["/kaggle/tmp/Hunyuan3D-2", "/kaggle/tmp"]
    import torch, hy_load
    from PIL import Image
    pipe = hy_load.load_shape("cuda")
    try: pipe.enable_flashvdm(topk_mode="merge")
    except Exception as e: print("no flashvdm", e)
    for uid in uids:
        t = time.time()
        try:
            im = prepare(Image.open(f"/kaggle/tmp/bench/{uid}/input.png"))
            with torch.no_grad():
                mesh = pipe(image=im, num_inference_steps=5, octree_resolution=256, num_chunks=20000,
                            generator=torch.manual_seed(0), output_type="trimesh")[0]
            mesh = hy_load.clean_mesh(mesh, 60000); mesh.export(f"{OUT}/{uid}.glb")
            q.put((uid, round(time.time() - t, 1), None))
        except Exception as e:
            q.put((uid, round(time.time() - t, 1), repr(e)[:300]))
        torch.cuda.empty_cache()
        print(f"gpu{gpu} {uid[:10]} {time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    setup()
    import torch
    uids = [e["uid"] for e in json.load(open("/kaggle/tmp/bench/index.json"))]
    n = max(1, torch.cuda.device_count()); q = mp.Queue()
    ps = [mp.get_context("spawn").Process(target=worker, args=(g, uids[g::n], q)) for g in range(n)]
    t0 = time.time(); [p.start() for p in ps]
    times = {}
    for _ in uids:
        uid, sec, err = q.get(); times[uid] = {"sec": sec, "error": err}
        json.dump({"model": MODEL, "total_min": round((time.time() - t0) / 60, 1), "items": times}, open(f"{OUT}/times.json", "w"))
    [p.join() for p in ps]
    print("done", len(times), "in", round((time.time() - t0) / 60, 1), "min")
