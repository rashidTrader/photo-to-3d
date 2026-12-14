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

def load_shape(device='cuda'):
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    with fast_half_init():
        p = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini-turbo',
                                                             use_safetensors=True, variant='fp16', device=device, dtype=torch.float16)
    # a few training-only weights (the VAE's encoder) are not in the file: give them zeros instead of leftover memory
    with torch.no_grad():
        for part in (p.model, p.vae, p.conditioner):
            for t in list(part.parameters()) + list(part.buffers()):
                if t.is_floating_point() and not torch.isfinite(t).all():
                    t.zero_()
    return p
