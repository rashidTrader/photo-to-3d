"""Peek into the HY3D-Bench test archives without downloading them whole: list the first entries and
show the structure of one mesh, one image pack and its camera list."""
import tarfile, io, json, sys, urllib.request, numpy as np
BASE = "https://huggingface.co/datasets/tencent/HY3D-Bench/resolve/main/full/test/"
def stream(path, n):
    r = urllib.request.urlopen(BASE + path)
    with tarfile.open(fileobj=r, mode="r|gz") as t:
        for i, m in enumerate(t):
            data = t.extractfile(m).read() if m.isfile() else b""
            yield m, data
            if i + 1 >= n: break
print("== meshes")
for m, d in stream("water_tight_meshes/chunk_1263.tar.gz", 6):
    print(m.name, m.size)
    if m.isfile() and len(d) < 50e6 and m.name.endswith(('.ply', '.obj', '.glb', '.npz', '.npy')):
        if m.name.endswith('.npz'):
            z = np.load(io.BytesIO(d), allow_pickle=True); print("  npz keys", {k: z[k].shape for k in z.files})
print("== images")
for m, d in stream("images/chunk_1263.tar.gz", 3):
    print(m.name, m.size)
    if m.name.endswith('.npz'):
        z = np.load(io.BytesIO(d), allow_pickle=True); print("  keys", z.files[:40])
        if 'transforms.json' in z.files:
            tj = json.load(io.BytesIO(z['transforms.json'].tobytes()))
            print("  transforms top keys", list(tj.keys()))
            for i, f in enumerate(tj['frames'][:40]):
                print("  frame", i, {k: (v if not isinstance(v, list) else (np.round(np.array(v), 3).tolist() if len(str(v)) < 300 else 'matrix')) for k, v in f.items()})
        from PIL import Image
        for k in z.files[:2]:
            if k.endswith('.png'): im = Image.open(io.BytesIO(z[k].tobytes())); print("  ", k, im.size, im.mode)
        break
