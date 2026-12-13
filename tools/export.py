"""Export TripoSR to two ONNX graphs for the phone, compress the big one, and check
the phone pipeline (written here in numpy, mirrored later in Kotlin) against the original."""
import os, sys, time, json
import numpy as np, torch, torch.nn as nn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(HERE, "stub")); sys.path.insert(0, os.path.join(HERE, "TripoSR"))
from tsr.system import TSR
from tsr.utils import resize_foreground

R_RADIUS, THRESH, RES = 0.87, 25.0, 128
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
model.renderer.set_chunk_size(0); model.eval()
# the ViT resizes its position grid at run time, which the ONNX tracer cannot record; the phone always sends 512x512,
# so compute that grid once and use it as a constant
_emb = model.image_tokenizer.model.embeddings
with torch.no_grad():
    _fixed = _emb.interpolate_pos_encoding(torch.zeros(1, (512 // 16) ** 2 + 1, _emb.position_embeddings.shape[-1]), 512, 512).clone()
_emb.interpolate_pos_encoding = lambda embeddings, height, width: _fixed
# attention over 3072 triplane tokens makes a 16 x 3072 x 3072 score matrix (600 MB) at once; on a phone that is too much.
# Compute it 384 query rows at a time instead: same result, a fraction of the memory.
import types, torch.nn.functional as _F
import tsr.models.transformer.attention as _A
def _chunked_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, CH=384):
    kt = k.transpose(-1, -2) * (q.shape[-1] ** -0.5)
    return torch.cat([torch.matmul(torch.matmul(q[:, :, i:i + CH], kt).softmax(-1), v) for i in range(0, q.shape[2], CH)], 2)
_A.F = types.SimpleNamespace(**{n: getattr(_F, n) for n in dir(_F) if not n.startswith("__")})
_A.F.scaled_dot_product_attention = _chunked_sdpa

class Encoder(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, image):                       # [1,3,512,512], values 0..1, grey 0.5 background
        tok = s.m.image_tokenizer(image[:, None])  # B Nv C Nt
        b, nv, c, nt = tok.shape
        tok = tok.permute(0, 1, 3, 2).reshape(b, nv * nt, c)
        t = s.m.backbone(s.m.tokenizer(b), encoder_hidden_states=tok)
        return s.m.post_processor(s.m.tokenizer.detokenize(t))  # [1,3,40,64,64]

class Decoder(nn.Module):
    def __init__(s, m): super().__init__(); s.d = m.decoder
    def forward(s, feats):                        # [N,120] = plane xy 40 | plane xz 40 | plane yz 40
        o = s.d(feats)
        return torch.cat([torch.exp(o["density"] - 1.0), torch.sigmoid(o["features"])], -1)  # [N,4]: density, r, g, b

enc, dec = Encoder(model).eval(), Decoder(model).eval()
x = torch.rand(1, 3, 512, 512)
with torch.no_grad():
    t0 = time.time(); tp = enc(x); say("torch encoder", tuple(tp.shape), f"{time.time()-t0:.1f}s")
    torch.onnx.export(enc, x, f"{OUT}/encoder.onnx", input_names=["image"], output_names=["triplanes"], opset_version=17, do_constant_folding=True)
    torch.onnx.export(dec, torch.rand(1000, 120), f"{OUT}/decoder.onnx", input_names=["features"], output_names=["out"],
                      dynamic_axes={"features": {0: "n"}, "out": {0: "n"}}, opset_version=17)
say("encoder.onnx MB", os.path.getsize(f"{OUT}/encoder.onnx") / 1e6)

from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(f"{OUT}/encoder.onnx", f"{OUT}/encoder_q8.onnx", weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"])
say("encoder_q8.onnx MB", os.path.getsize(f"{OUT}/encoder_q8.onnx") / 1e6)

import onnxruntime as ort, subprocess
def peak_mb(path):
    code = ("import onnxruntime as ort,numpy as np,resource;o=ort.SessionOptions();o.enable_cpu_mem_arena=False;o.enable_mem_pattern=False;o.intra_op_num_threads=4;"
            f"s=ort.InferenceSession('{path}',o,providers=['CPUExecutionProvider']);s.run(None,{{'image':np.random.rand(1,3,512,512).astype(np.float32)}});"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)")
    return int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() or -1)
say("peak memory MB, 8-bit encoder:", peak_mb(f"{OUT}/encoder_q8.onnx"), " full encoder:", peak_mb(f"{OUT}/encoder.onnx"))
so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
S = {k: ort.InferenceSession(f"{OUT}/{k}.onnx", so, providers=["CPUExecutionProvider"]) for k in ["encoder", "encoder_q8", "decoder"]}

# ---------- the phone pipeline, in numpy ----------
def prep(img):  # RGBA PIL -> [1,3,512,512]
    img = resize_foreground(img, 0.85)
    a = np.asarray(img).astype(np.float32) / 255
    rgb = a[..., :3] * a[..., 3:4] + (1 - a[..., 3:4]) * 0.5
    rgb = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((512, 512), Image.BILINEAR)).astype(np.float32) / 255
    return rgb.transpose(2, 0, 1)[None].copy()

def sample(plane, u, v):  # plane [C,H,W]; u -> width, v -> height, in -1..1 (grid_sample, align_corners=False, zero pad)
    C, H, W = plane.shape
    x = ((u + 1) * W - 1) / 2; y = ((v + 1) * H - 1) / 2
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64); fx = x - x0; fy = y - y0
    out = np.zeros((len(u), C), np.float32)
    for dx, dy, w in [(0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)]:
        xi, yi = x0 + dx, y0 + dy; ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        out[ok] += plane[:, yi[ok], xi[ok]].T * w[ok, None]
    return out

def query(tp, pts):  # pts in -1..1, [N,3] -> [N,4]
    res = []
    for s in range(0, len(pts), 262144):
        p = pts[s:s + 262144]
        f = np.concatenate([sample(tp[0], p[:, 0], p[:, 1]), sample(tp[1], p[:, 0], p[:, 2]), sample(tp[2], p[:, 1], p[:, 2])], 1)
        res.append(S["decoder"].run(None, {"features": f})[0])
    return np.concatenate(res)

from skimage.measure import marching_cubes
def mesh(tp, R=RES):
    g = np.linspace(-1, 1, R, dtype=np.float32)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    dens = query(tp, np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1))[:, 0].reshape(R, R, R)
    occ = dens > THRESH
    if not occ.any() or occ.all(): return None, None, None, occ
    v, f, _, _ = marching_cubes(dens, THRESH)
    v = v / (R - 1) * 2 - 1                         # -1..1
    col = query(tp, v.astype(np.float32))[:, 1:4]
    return v * R_RADIUS, f, col, occ

def views(occ, tp, R=RES):  # simple renders of the occupied voxels: first hit along each axis, coloured by the model
    g = np.linspace(-1, 1, R, dtype=np.float32); imgs = []
    # display orientation used by the TripoSR demo: rotate -90 about x, then 90 about y
    for name, axis, flip in [("front", 0, True), ("side", 1, True), ("back", 0, False), ("top", 2, False)]:
        o = np.moveaxis(occ, axis, 0)
        if flip: o = o[::-1]
        hit = o.argmax(0); any_ = o.any(0)
        idx = np.argwhere(any_)
        pts = []
        for (a, b) in idx:
            k = hit[a, b]; kk = (R - 1 - k) if flip else k
            c = [0, 0, 0]; c[axis] = kk; others = [i for i in range(3) if i != axis]; c[others[0]] = a; c[others[1]] = b
            pts.append(c)
        img = np.full((R, R, 3), 255, np.uint8)
        if pts:
            pts = np.array(pts); cols = query(tp, g[pts])[:, 1:4]
            shade = 1 - 0.5 * (hit[any_] / R)
            img[idx[:, 0], idx[:, 1]] = (np.clip(cols * shade[:, None], 0, 1) * 255).astype(np.uint8)
        imgs.append((name, img))
    return imgs

report = {}
tests = [("chair", "TripoSR/examples/chair.png"), ("teapot", "TripoSR/examples/teapot.png"), ("robot", "TripoSR/examples/robot.png"), ("creature", "test/creature.jpg")]
import rembg
sess = rembg.new_session()
for name, path in tests:
    im = Image.open(os.path.join(HERE, path))
    if im.mode != "RGBA" or im.getextrema()[3][0] == 255: im = rembg.remove(im.convert("RGB"), session=sess)
    x = prep(im)
    r = {}
    t0 = time.time(); tp = S["encoder"].run(None, {"image": x})[0][0]; r["enc_fp32_s"] = round(time.time() - t0, 1)
    t0 = time.time(); tq = S["encoder_q8"].run(None, {"image": x})[0][0]; r["enc_q8_s"] = round(time.time() - t0, 1)
    with torch.no_grad(): tt = enc(torch.from_numpy(x))[0].numpy()
    r["onnx_vs_torch_corr"] = float(np.corrcoef(tp.ravel(), tt.ravel())[0, 1])
    r["q8_vs_fp32_corr"] = float(np.corrcoef(tp.ravel(), tq.ravel())[0, 1])
    t0 = time.time(); v, f, c, occ = mesh(tp); r["mesh_s"] = round(time.time() - t0, 1)
    v2, f2, c2, occ2 = mesh(tq)
    r["fp32_faces"] = 0 if f is None else int(len(f)); r["q8_faces"] = 0 if f2 is None else int(len(f2))
    r["q8_vs_fp32_IoU"] = float((occ & occ2).sum() / max(1, (occ | occ2).sum()))
    # original TripoSR mesh, same resolution, to prove the numpy pipeline is the same
    with torch.no_grad():
        ref = model.extract_mesh(torch.from_numpy(tt)[None], True, resolution=RES)[0]
    r["original_faces"] = int(len(ref.faces))
    r["original_vs_phone_bbox"] = [np.round(ref.bounds, 3).tolist(), np.round([v.min(0), v.max(0)], 3).tolist() if v is not None else None]
    say(name, json.dumps(r)); report[name] = r
    strip = np.concatenate([np.asarray(Image.fromarray((x[0].transpose(1, 2, 0) * 255).astype(np.uint8)).resize((RES, RES)))] +
                           [img for _, img in views(occ, tp)] + [img for _, img in views(occ2, tq)], 1)
    Image.fromarray(strip).save(f"{OUT}/{name}.png")
json.dump(report, open(f"{OUT}/report.json", "w"), indent=1)
open(f"{OUT}/report.md", "w").write("# TripoSR export check\n\nEach png: input | fp32 front, side, back, top | q8 front, side, back, top\n\n```\n" + "\n".join(log) + "\n```\n")
