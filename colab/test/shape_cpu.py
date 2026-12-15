"""On a CPU (GitHub has no GPU): make a shape from the test photo with Hunyuan3D-2mini like the notebook, paint it from
the photo, and save renders to look at. Slow, but checks the notebook's code end to end."""
import sys, time, os, torch, numpy as np
sys.path.insert(0, 'Hunyuan3D-2'); sys.path.insert(0, 'colab')
import hy_load
from PIL import Image
from hy3dgen.rembg import BackgroundRemover
os.makedirs('out', exist_ok=True)
t0 = time.time()
pipe = hy_load.load_shape('cpu'); pipe.to('cpu', torch.float32)
print(f"RESULT loaded in {time.time()-t0:.0f} s")
img = Image.open('tools/test/creature.jpg').convert('RGB')
img = BackgroundRemover()(img)
# same framing as the notebook's prepare()
a = img.getchannel('A'); box = a.point(lambda v: 255 if v > 20 else 0).getbbox(); obj = img.crop(box); s = int(max(obj.size) / 0.85)
sq = Image.new('RGBA', (s, s), (255, 255, 255, 0)); sq.paste(obj, ((s - obj.width) // 2, (s - obj.height) // 2), obj); im = sq.resize((512, 512))
im.save('out/input.png')
t1 = time.time()
with torch.no_grad():
    mesh = pipe(image=im, num_inference_steps=5, octree_resolution=160, num_chunks=4000, generator=torch.manual_seed(0), output_type='trimesh')[0]
print(f"RESULT shape {len(mesh.faces)} faces in {time.time()-t1:.0f} s")
from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover
mesh = FaceReducer()(DegenerateFaceRemover()(FloaterRemover()(mesh)), max_facenum=40000)
t2 = time.time()
painted, iou, seen = hy_load.paint_from_photo(mesh, im)
print(f"RESULT painted in {time.time()-t2:.0f} s, outline overlap {iou:.2f}, texels from photo {seen:.2f}")
painted.export('out/model.glb')
fit = hy_load._silhouette_fit(np.asarray(mesh.vertices), np.asarray(mesh.faces), (np.asarray(im)[..., 3] > 127).astype(np.uint8))
print("RESULT fit (iou, axis a, axis b, sign a, sign b, scale, .., depth axis):", [round(float(x), 3) for x in fit])
