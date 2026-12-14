"""Builds Photo_Text_to_3D.ipynb: photo or text -> textured 3D model with Hunyuan3D-2 on a free Colab T4.
Everything runs inside the notebook's own cells (free Colab may stop sessions that serve a separate web app)."""
import json, sys

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# 📸✍️ फ़ोटो या लिखे हुए से 3D मॉडल (Hunyuan3D-2)

**शुरू करने के 3 कदम:**
1. ऊपर मेन्यू: **Runtime → Change runtime type → T4 GPU → Save**
2. **Runtime → Run all** (पहली बार 10–15 मिनट: install और models download)
3. नीचे **📸 फ़ोटो से 3D** या **✍️ लिखकर 3D** वाले cell में अपना काम करें और ▶ दबाएँ

हर मॉडल `/content/outputs` में GLB बनकर सेव होता है और अपने-आप डाउनलोड भी होता है। आख़िरी cell सब को एक zip में देता है।

Models: Tencent Hunyuan3D-2mini (आकार) और Hunyuan3D-2 Paint (रंग) — Tencent Hunyuan Non-Commercial License, निजी इस्तेमाल के लिए। लिखे हुए से फ़ोटो: SDXL-Turbo (Stability AI, non-commercial)।
""")

code("""
#@title ⚙️ सेटिंग
TEXTURE = True  #@param {type:"boolean"}
QUALITY = "Fast" #@param ["Fast", "High"]
AUTO_DOWNLOAD = True #@param {type:"boolean"}
SAVE_TO_DRIVE = False #@param {type:"boolean"}
# TEXTURE: रंगीन मॉडल। 'Session crashed' आए तो False करके Run all करें (सिर्फ़ सफ़ेद आकार बनेगा)।
# QUALITY: Fast = तेज़ (हर मॉडल ~1 मिनट), High = ज़्यादा बारीक आकार (धीमा)।
# SAVE_TO_DRIVE: मॉडल आपकी Google Drive के 'Photo to 3D' फ़ोल्डर में भी सेव हों।
""")

code("""
#@title 1️⃣ GPU चेक
import torch, subprocess
assert torch.cuda.is_available(), '❌ GPU नहीं मिला! Runtime → Change runtime type → T4 GPU चुनें, फिर Run all'
print('✅ GPU:', torch.cuda.get_device_name(0))
print(subprocess.run(['nvidia-smi', '--query-gpu=memory.total,memory.used', '--format=csv'], capture_output=True, text=True).stdout)
""")

code("""
#@title 2️⃣ Install (5–10 मिनट, सिर्फ़ पहली बार)
import os, subprocess, torch
def sh(c):
    print('$', c); r = subprocess.run(c, shell=True, text=True, capture_output=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit('❌ यह कदम नहीं चला: ' + c + '  (आख़िरी 20 लाइनें Claude को भेजें)')
if not os.path.exists('/content/Hunyuan3D-2'):
    sh('git clone --depth 1 https://github.com/Tencent/Hunyuan3D-2 /content/Hunyuan3D-2')
os.chdir('/content/Hunyuan3D-2')
if not os.path.exists('/content/.hy3d_installed_v2'):
    # versions Hunyuan3D-2 was built for (the newest transformers renamed parts of its image encoder)
    sh('pip install -q ninja pybind11 einops omegaconf trimesh pymeshlab pygltflib xatlas rembg onnxruntime accelerate "diffusers==0.31.0" "transformers==4.46.3" "huggingface_hub<0.26" opencv-python sentencepiece sacremoses psutil')
    sh('pip install -q --no-deps -e .')
    if TEXTURE:
        cc = torch.cuda.get_device_capability(0)
        os.environ['TORCH_CUDA_ARCH_LIST'] = f'{cc[0]}.{cc[1]}'   # build only for this GPU: much faster
        sh('cd hy3dgen/texgen/custom_rasterizer && pip install -q --no-build-isolation .')
        sh('cd hy3dgen/texgen/differentiable_renderer && python setup.py build_ext --inplace')
    open('/content/.hy3d_installed_v2', 'w').write('ok')
print('✅ Install पूरा')
""")

code("""
#@title 3️⃣ Models लोड करें और 3D बनाने वाला हिस्सा तैयार करें
import os, sys, gc, time, re, random, base64, traceback
sys.path.insert(0, '/content/Hunyuan3D-2'); os.chdir('/content/Hunyuan3D-2')
import torch, transformers
if transformers.__version__ != '4.46.3':
    raise SystemExit('⚠️ पुराना session चल रहा है। ☰ → Runtime → Disconnect and delete runtime दबाएँ, फिर ☰ → Runtime → Run all।')
from PIL import Image
from IPython.display import display, HTML
from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer, FloaterRemover, DegenerateFaceRemover

OUT = '/content/outputs'; os.makedirs(OUT, exist_ok=True)
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive'); DRIVE = '/content/drive/MyDrive/Photo to 3D'; os.makedirs(DRIVE, exist_ok=True)

print('आकार वाला model लोड हो रहा है (0.6B)…')
# Hunyuan3D first builds the model in full precision (~7.6 GB) and then reads the 3.8 GB file on top: more than free
# Colab's ~12 GB of RAM. Building it straight in half precision needs about half, and it runs in half precision anyway.
torch.set_default_dtype(torch.float16)
try:
    shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini-turbo',
                                                             use_safetensors=True, variant='fp16', device='cuda', dtype=torch.float16)
finally:
    torch.set_default_dtype(torch.float32)
gc.collect(); torch.cuda.empty_cache()
import psutil
print(f'RAM इस्तेमाल: {psutil.virtual_memory().used/1e9:.1f} GB / {psutil.virtual_memory().total/1e9:.1f} GB, GPU: {torch.cuda.memory_allocated()/1e9:.1f} GB')
try:
    shape.enable_flashvdm(topk_mode='merge')
except Exception as e:
    print('FlashVDM बंद:', e)
rembg = BackgroundRemover()
floater, degen, reducer = FloaterRemover(), DegenerateFaceRemover(), FaceReducer()
tex = None

def free():
    gc.collect(); torch.cuda.empty_cache()

def load_tex():
    # the colour model is loaded on first use; it moves parts to the GPU only while they work (T4 has 15 GB)
    global tex
    if tex is None and TEXTURE:
        print('रंग वाला model लोड हो रहा है…')
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
        tex = Hunyuan3DPaintPipeline.from_pretrained('tencent/Hunyuan3D-2', subfolder='hunyuan3d-paint-v2-0-turbo')
        tex.enable_model_cpu_offload()
    return tex

def unload_tex():
    global tex
    tex = None; free()

def prepare(img):
    # background off, object centred on a square with some margin (what Hunyuan3D expects)
    img = img.convert('RGBA')
    a = img.getchannel('A')
    if a.getextrema()[0] == 255:            # no transparency yet: remove the background
        img = rembg(img.convert('RGB')); a = img.getchannel('A')
    box = a.point(lambda v: 255 if v > 20 else 0).getbbox() or (0, 0, img.width, img.height)
    obj = img.crop(box); s = int(max(obj.size) / 0.85)
    sq = Image.new('RGBA', (s, s), (255, 255, 255, 0)); sq.paste(obj, ((s - obj.width) // 2, (s - obj.height) // 2), obj)
    return sq.resize((512, 512), Image.LANCZOS)

def preview(path, title):
    size = os.path.getsize(path)
    if size > 25e6:
        print(f'(पूर्वावलोकन बहुत बड़ा है, {size/1e6:.0f} MB — फ़ाइल डाउनलोड करके देखें)'); return
    b64 = base64.b64encode(open(path, 'rb').read()).decode()
    display(HTML(f'''<div style="font:14px sans-serif;margin:6px 0">{title}</div>
<script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>
<model-viewer src="data:model/gltf-binary;base64,{b64}" camera-controls auto-rotate shadow-intensity="1" exposure="1.1"
 style="width:100%;max-width:520px;height:420px;background:#1b2330;border-radius:12px"></model-viewer>'''))

def make3d(img, name, seed=None):
    t0 = time.time(); seed = random.randint(0, 2**31 - 1) if seed is None else int(seed)
    name = ''.join(c for c in name if c not in '/:*?"<>|#&' + chr(92)).strip().replace(' ', '_')[:60] or 'model'
    im = prepare(img); im.save(f'{OUT}/{name}_input.png')
    with torch.no_grad():
        mesh = shape(image=im, num_inference_steps=5, octree_resolution=256 if QUALITY == 'Fast' else 380,
                     num_chunks=20000, generator=torch.manual_seed(seed), output_type='trimesh')[0]
    mesh = reducer(degen(floater(mesh)), max_facenum=40000 if QUALITY == 'Fast' else 80000)
    free(); coloured = False
    if TEXTURE:
        try:
            mesh = load_tex()(mesh, image=im); coloured = True
        except torch.cuda.OutOfMemoryError:
            print('⚠️ रंग के लिए GPU memory कम पड़ी — इस मॉडल का सिर्फ़ आकार सेव हो रहा है'); unload_tex()
        except Exception as e:
            print('⚠️ रंग नहीं चढ़ सका:', str(e)[:200])
        free()
    path = f'{OUT}/{name}.glb'; mesh.export(path)
    if SAVE_TO_DRIVE:
        import shutil; shutil.copy(path, DRIVE)
    print(f'✅ {name}.glb — {len(mesh.faces):,} triangles, {"रंगीन" if coloured else "बिना रंग"}, {time.time()-t0:.0f} s')
    preview(path, name)
    if AUTO_DOWNLOAD:
        from google.colab import files
        files.download(path)
    return path

print('✅ तैयार। अब नीचे फ़ोटो या लिखे हुए वाला cell चलाएँ।')
""")

code("""
#@title 📸 फ़ोटो से 3D — ▶ दबाएँ और फ़ोटो चुनें (एक साथ कई भी चुन सकते हैं)
if 'make3d' not in globals(): raise SystemExit('⚠️ पहले ऊपर ☰ → Runtime → Run all चलाएँ (या cell 3️⃣ तक सब चलाएँ), फिर यह cell।')
from google.colab import files
up = files.upload()
for fname, data in up.items():
    import io
    try:
        make3d(Image.open(io.BytesIO(data)), os.path.splitext(fname)[0])
    except Exception:
        traceback.print_exc(); print('❌', fname, 'नहीं बना — ऊपर की आख़िरी लाइनें Claude को भेजें')
    free()
""")

code("""
#@title ✍️ लिखकर 3D — हिंदी या English में लिखें; कई चीज़ें हों तो | से अलग करें
if 'make3d' not in globals(): raise SystemExit('⚠️ पहले ऊपर ☰ → Runtime → Run all चलाएँ (या cell 3️⃣ तक सब चलाएँ), फिर यह cell।')
PROMPTS = "लाल लकड़ी की कुर्सी | पीतल का पुराना लैंप | cute cartoon dragon toy" #@param {type:"string"}
EACH = 1 #@param {type:"slider", min:1, max:10, step:1}
# EACH = हर चीज़ के कितने अलग-अलग मॉडल बनें (हर बार थोड़ा अलग)
items = [p.strip() for p in PROMPTS.split('|') if p.strip()]

# Hindi -> English (the picture model understands English)
def to_english(texts):
    if not any(re.search('[\\u0900-\\u097F]', t) for t in texts):
        return texts
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-hi-en'); mt = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-hi-en')
    out = []
    for t in texts:
        if re.search('[\\u0900-\\u097F]', t):
            out.append(tok.decode(mt.generate(**tok([t], return_tensors='pt'), max_new_tokens=60)[0], skip_special_tokens=True))
        else:
            out.append(t)
    del mt; free(); return out

english = to_english(items)
for a, b in zip(items, english):
    if a != b: print(f'{a}  →  {b}')

# 1) all pictures first (picture model on the GPU), then free it, then 3D for each
unload_tex()
from diffusers import AutoPipelineForText2Image
t2i = AutoPipelineForText2Image.from_pretrained('stabilityai/sdxl-turbo', torch_dtype=torch.float16, variant='fp16').to('cuda')
jobs = []
for orig, en in zip(items, english):
    for k in range(EACH):
        seed = random.randint(0, 2**31 - 1)
        prompt = f'{en}, a single object, whole object visible, centered, plain white background, soft studio light, detailed, product photo'
        img = t2i(prompt=prompt, negative_prompt='cropped, multiple objects, text, watermark', num_inference_steps=2, guidance_scale=0.0,
                  width=512, height=512, generator=torch.manual_seed(seed)).images[0]
        jobs.append((img, f'{en}_{k+1}' if EACH > 1 else en, seed))
        display(img.resize((200, 200)))
del t2i; free()
for img, name, seed in jobs:
    try:
        make3d(img, name, seed)
    except Exception:
        traceback.print_exc(); print('❌', name, 'नहीं बना')
    free()
""")

code("""
#@title 📦 सारे मॉडल एक zip में डाउनलोड करें
import shutil
from google.colab import files
z = shutil.make_archive('/content/my_3d_models', 'zip', OUT)
print(len([f for f in os.listdir(OUT) if f.endswith('.glb')]), 'मॉडल'); files.download(z)
""")

md("""
### दिक्कत आए तो
- **Session crashed / RAM** → सेटिंग में `TEXTURE` हटाएँ, फिर **Runtime → Restart session → Run all**।
- **CUDA out of memory** → `QUALITY = Fast` रखें।
- **"GPU नहीं मिला" / "cannot connect to GPU"** → मुफ़्त GPU अभी खाली नहीं है; कुछ देर बाद फिर कोशिश करें।
- Session ~90 मिनट खाली रहने पर बंद हो जाता है — फिर **Run all** (दूसरी बार install जल्दी होता है अगर उसी session में हों; नया session हो तो फिर 10–15 मिनट)।
- GLB फ़ाइल ऐप में, या फ़ोन पर किसी भी 3D viewer में खुलती है।
- कोई और error आए तो उसकी आख़िरी 20 लाइनें Claude को भेजें।
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
print("wrote", sys.argv[1], len(cells), "cells")
