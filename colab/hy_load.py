"""Load the Hunyuan3D-2mini shape model on free Colab: in half precision (about 8.7 GB of RAM instead of 12.4 GB,
free Colab has ~12.7 GB) and without filling the new model with random numbers first, which the file then
overwrites anyway (in half precision that alone took over 10 minutes on a CPU)."""
import contextlib, torch, torch.nn as nn

@contextlib.contextmanager
def fast_half_init():
    inits = [n for n in dir(nn.init) if n.endswith('_') and not n.startswith('_')]
    saved_init = {n: getattr(nn.init, n) for n in inits}
    layers = [nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.LayerNorm, nn.GroupNorm, nn.Embedding]
    saved_reset = {c: c.reset_parameters for c in layers}
    for n in inits: setattr(nn.init, n, lambda t, *a, **k: t)
    for c in layers: c.reset_parameters = lambda self: None
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.float16)
    try:
        try:
            from transformers.modeling_utils import no_init_weights
            ctx = no_init_weights()
        except Exception:
            ctx = contextlib.nullcontext()
        with ctx:
            yield
    finally:
        torch.set_default_dtype(old)
        for n, f in saved_init.items(): setattr(nn.init, n, f)
        for c, f in saved_reset.items(): c.reset_parameters = f

def load_shape(device='cuda', repo='tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini-turbo', safetensors=True, cls=None):
    """Hunyuan3D shape model, loaded fast in half precision. cls: the pipeline class (2.1 has its own package)."""
    if cls is None:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline as cls
    with fast_half_init():
        p = cls.from_pretrained(repo, subfolder=subfolder, use_safetensors=safetensors, variant='fp16', device=device, dtype=torch.float16)
    # a few training-only weights (the VAE's encoder) are not in the file: give them zeros instead of leftover memory
    with torch.no_grad():
        for part in (p.model, p.vae, p.conditioner):
            for t in list(part.parameters()) + list(part.buffers()):
                if t.is_floating_point() and not torch.isfinite(t).all():
                    t.zero_()
    return p


# ---------- colour from the photo (instead of Hunyuan's paint model, which needs ~18 GB of downloads and too much RAM)
import numpy as np

def _silhouette_fit(V, F, mask):
    """Find how the mesh lines up with the photo: try every axis order and direction, project straight on
    (the photo is a front view), scale to the photo's object box, keep the best overlap with the photo's outline."""
    import cv2, itertools
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    box = (xs.min(), ys.min(), xs.max(), ys.max())
    best = None
    for a, b in itertools.permutations(range(3), 2):
        for sa, sb in itertools.product((1, -1), (1, -1)):
            u, v = sa * V[:, a], -sb * V[:, b]          # image right, image down
            # place the mesh's projected box on the photo's object box (same centre, same size)
            su = (box[2] - box[0]) / max(1e-6, u.max() - u.min()); sv = (box[3] - box[1]) / max(1e-6, v.max() - v.min())
            s = (su + sv) / 2
            cu, cv_ = (box[0] + box[2]) / 2 - s * (u.max() + u.min()) / 2, (box[1] + box[3]) / 2 - s * (v.max() + v.min()) / 2
            P = np.stack([u * s + cu, v * s + cv_], 1)
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(P[f]).astype(np.int32) for f in F[:: max(1, len(F) // 20000)]], 1)
            iou = (m & mask).sum() / max(1, (m | mask).sum())
            if best is None or iou > best[0]:
                depth_axis = 3 - a - b
                best = (iou, a, b, sa, sb, s, cu, cv_, depth_axis)
    return best

def paint_from_photo(mesh, img_rgba, size=1024):
    """Give a trimesh a texture: the photo where the camera saw the object, the colour of the nearest seen point
    elsewhere. Returns (textured mesh, overlap of mesh and photo outline 0..1)."""
    import cv2, trimesh, xatlas
    from scipy.spatial import cKDTree
    from PIL import Image
    img = np.asarray(img_rgba.convert('RGBA').resize((512, 512)))
    mask = (img[..., 3] > 127).astype(np.uint8); rgb = img[..., :3]
    V = np.asarray(mesh.vertices, np.float64); F = np.asarray(mesh.faces, np.int64)
    iou, a, b, sa, sb, s, cu, cv_, d = _silhouette_fit(V, F, mask)
    P = np.stack([sa * V[:, a] * s + cu, -sb * V[:, b] * s + cv_], 1)
    # which side is nearer the camera: the side whose surface covers the outline more from the front
    depth = V[:, d]
    # the front is the side facing the camera; try both and keep the one where seen points match the photo's colours
    # better (the photo is of the front). Simple test: the visible-face normals point towards the camera.
    nz = mesh.face_normals[:, d]
    front_sign = 1 if (nz * mesh.area_faces).clip(0).sum() >= (-nz * mesh.area_faces).clip(0).sum() else -1
    # z-buffer by painting faces far to near: the last face drawn at a pixel is the one in front
    fz = (depth[F].mean(1)) * front_sign
    order = np.argsort(fz)
    idbuf = np.full((512, 512), -1, np.int32)
    for fi in order:
        cv2.fillConvexPoly(idbuf, np.round(P[F[fi]]).astype(np.int32), int(fi))
    seen_faces = np.zeros(len(F), bool); seen_faces[np.unique(idbuf[idbuf >= 0])] = True
    # UV atlas, then for every texel: its 3D point and its face
    vmap, idx, uv = xatlas.parametrize(V.astype(np.float32), F.astype(np.uint32))
    V2, P2 = V[vmap], P[vmap]
    T = np.zeros((size, size, 3), np.uint8); fid = np.full((size, size), -1, np.int32)
    UVp = uv * (size - 1); UVp[:, 1] = (size - 1) - UVp[:, 1]
    for k, f in enumerate(idx):
        cv2.fillConvexPoly(fid, np.round(UVp[f]).astype(np.int32), k)
    ty, tx = np.nonzero(fid >= 0); tf = fid[ty, tx]
    tri = UVp[idx[tf]]                                    # barycentric of each texel in its triangle
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]; p = np.stack([tx, ty], 1).astype(np.float64)
    d00 = ((v1 - v0) ** 2).sum(1); d01 = ((v1 - v0) * (v2 - v0)).sum(1); d11 = ((v2 - v0) ** 2).sum(1)
    d20 = ((p - v0) * (v1 - v0)).sum(1); d21 = ((p - v0) * (v2 - v0)).sum(1); den = d00 * d11 - d01 * d01; den[den == 0] = 1e-9
    w1 = ((d11 * d20 - d01 * d21) / den).clip(0, 1); w2 = ((d00 * d21 - d01 * d20) / den).clip(0, 1); w0 = (1 - w1 - w2).clip(0, 1)
    W3 = np.stack([w0, w1, w2], 1)[..., None]
    X3 = (V2[idx[tf]] * W3).sum(1); X2 = (P2[idx[tf]] * W3).sum(1)
    # a texel takes the photo if its face is in front at its pixel (or a neighbour's face is: edges), and the photo has the object there
    face_of_texel = tf  # index into idx == original faces order (xatlas keeps face order)
    px = np.clip(np.round(X2).astype(int), 0, 511)
    seen = seen_faces[face_of_texel] & (mask[px[:, 1], px[:, 0]] > 0)
    T[ty[seen], tx[seen]] = rgb[px[seen, 1], px[seen, 0]]
    # unseen texels: colour of the nearest seen point on the surface
    if seen.any() and (~seen).any():
        tree = cKDTree(X3[seen]); _, nn = tree.query(X3[~seen], k=4)
        cols = T[ty[seen], tx[seen]][nn].astype(np.float32).mean(1)
        T[ty[~seen], tx[~seen]] = cols.astype(np.uint8)
    # fill the gaps between islands so edges do not show seams
    empty = (fid < 0).astype(np.uint8)
    T = cv2.inpaint(T, empty, 3, cv2.INPAINT_TELEA)
    tex = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(T))
    out = trimesh.Trimesh(vertices=V2, faces=idx, visual=tex, process=False)
    return out, float(iou), float(seen.mean())


def clean_mesh(mesh, max_faces=40000):
    """Tidy a raw shape without pymeshlab (its newest version cannot read files on Colab's Python 3.13):
    drop small floating bits, broken faces, and reduce to max_faces triangles."""
    import trimesh
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces()); mesh.remove_unreferenced_vertices()
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        big = max(p.area for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if p.area >= 0.02 * big])
    if len(mesh.faces) > max_faces:
        import fast_simplification
        v, f = fast_simplification.simplify(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32),
                                            target_reduction=1 - max_faces / len(mesh.faces))
        mesh = trimesh.Trimesh(v, f, process=True)
    return mesh
