"""Loads the shape model like the notebook (colab/hy_load.py) and checks RAM, time and that every weight equals the file."""
import sys, resource, time, torch
sys.path.insert(0, 'Hunyuan3D-2'); sys.path.insert(0, 'colab')
import hy_load
t0 = time.time()
p = hy_load.load_shape('cpu')
print(f"RESULT fast: peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB, {time.time()-t0:.0f} s")
bad = [n for part in (p.model, p.vae, p.conditioner) for n, t in part.state_dict().items() if t.is_floating_point() and not torch.isfinite(t).all()]
print("RESULT non-finite tensors:", len(bad), bad[:5])
# compare with the file
import safetensors.torch, glob, os
f = [x for x in glob.glob(os.path.expanduser('~/.cache/**/model.fp16.safetensors'), recursive=True) if 'dit-v2-mini-turbo' in x][0]
ck = safetensors.torch.load_file(f); diff = 0; missing = 0
for name, part in (('model', p.model), ('vae', p.vae), ('conditioner', p.conditioner)):
    sd = part.state_dict()
    for k, v in sd.items():
        key = f'{name}.{k}'
        if key in ck: diff = max(diff, (ck[key].float() - v.float()).abs().max().item())
        elif v.is_floating_point(): missing += 1
print(f"RESULT max difference from file {diff}, weights not in file {missing}")
