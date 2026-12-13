# stand-in for torchmcubes (needs a C++ build); same output convention
import torch
from skimage.measure import marching_cubes as _mc
def marching_cubes(vol, level):
    v, f, _, _ = _mc(vol.cpu().numpy(), level)
    return torch.from_numpy(v[:, [2, 1, 0]].copy()).float(), torch.from_numpy(f.copy()).long()
