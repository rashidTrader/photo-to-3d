"""Loads the Hunyuan3D-2mini shape model the way the notebook does and reports the peak RAM (free Colab has ~12.7 GB)."""
import sys, resource, time, torch
sys.path.insert(0, 'Hunyuan3D-2')
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
half = sys.argv[1] == 'half'
t0 = time.time()
if half: torch.set_default_dtype(torch.float16)
try:
    p = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini-turbo',
                                                         use_safetensors=True, variant='fp16', device='cpu', dtype=torch.float16)
finally:
    torch.set_default_dtype(torch.float32)
dt = {str(x.dtype) for x in p.model.parameters()}
print(f"RESULT {sys.argv[1]}: peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB, {time.time()-t0:.0f} s, model dtypes {dt}")
