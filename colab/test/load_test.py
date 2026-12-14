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
ck = safetensors.torch.load_file(f); diff = 0; missing = 0; miss = []
for name, part in (('model', p.model), ('vae', p.vae), ('conditioner', p.conditioner)):
    sd = part.state_dict()
    for k, v in sd.items():
        key = f'{name}.{k}'
        if key in ck: diff = max(diff, (ck[key].float() - v.float()).abs().max().item())
        elif v.is_floating_point(): missing += 1; miss.append(key)
print(f"RESULT max difference from file {diff}, weights not in file {missing}")
import collections
print("RESULT missing groups:", dict(collections.Counter('.'.join(k.split('.')[:3]) for k in miss)))
# what the original way gives those values (default start values), to see if any is a fixed value like ones
import torch.nn as nn
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
q = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini-turbo', use_safetensors=True, variant='fp16', device='cpu', dtype=torch.float16)
ref = {f'{n}.{k}': v for n, part in (('model', q.model), ('vae', q.vae), ('conditioner', q.conditioner)) for k, v in part.state_dict().items()}
mine = {f'{n}.{k}': v for n, part in (('model', p.model), ('vae', p.vae), ('conditioner', p.conditioner)) for k, v in part.state_dict().items()}
const = [k for k in miss if ref[k].numel() > 1 and ref[k].float().std() == 0]
print("RESULT missing weights that are a fixed value in the original:", len(const), [(k, ref[k].flatten()[0].item()) for k in const[:10]])
differ = [k for k in miss if not torch.equal(ref[k].float(), mine[k].float())]
print("RESULT missing weights that differ:", len(differ), differ[:10])
