"""Build the app's copy of the Photo to 3D page: libraries bundled for offline use, saving through Android,
and the TripoSR card that talks to the Kotlin side. Usage: make_www.py <artifact folder> <three package> <tf.min.js> <blob folder>"""
import os, sys, shutil, re
src, three, tfjs, blobs = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
assets = os.path.join(here, "..", "app", "src", "main", "assets")
www = os.path.join(assets, "www")
shutil.rmtree(www, ignore_errors=True); os.makedirs(os.path.join(www, "lib"))
s = open(os.path.join(src, "index.html")).read()

def rep(a, b, count=1):
    global s
    assert s.count(a) == count, a[:80]
    s = s.replace(a, b)

# 1. libraries from the APK, not the internet
for f in ["build/three.min.js", "examples/js/controls/OrbitControls.js", "examples/js/exporters/GLTFExporter.js",
          "examples/js/geometries/RoundedBoxGeometry.js", "examples/js/environments/RoomEnvironment.js"]:
    shutil.copy(os.path.join(three, f), os.path.join(www, "lib", os.path.basename(f)))
    rep(f"https://cdn.jsdelivr.net/npm/three@0.147.0/{f}", "lib/" + os.path.basename(f))
shutil.copy(tfjs, os.path.join(www, "lib", "tf.min.js"))
rep("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js", "lib/tf.min.js")
shutil.copytree(os.path.join(src, "ai"), os.path.join(www, "ai"), ignore=shutil.ignore_patterns("depth.part*", "*.onnx"))
os.makedirs(os.path.join(assets, "blob"), exist_ok=True)
for b in re.findall(r"/_blob/([0-9a-f]{32})", s):
    shutil.copy(os.path.join(blobs, b), os.path.join(assets, "blob", b))

# 2. stand-in for the claude.ai runtime: files are saved through Android; Claude-only features stay hidden
rep('<script>\n{\nconst $=id=>', """<script>
if(window.Android&&!window.claude){window.claude={use:async n=>{
  if(n==='downloads')return{save:async({filename,data})=>{
    const b=data instanceof Blob?data:new Blob([data]),u=new Uint8Array(await b.arrayBuffer());let t='';
    for(let i=0;i<u.length;i+=32768)t+=String.fromCharCode.apply(null,u.subarray(i,i+32768));
    if(!Android.saveFile(filename,btoa(t)))throw{code:'unavailable'};return{status:'saved'}}};
  return null}}}
</script>
<script>
{
const $=id=>""")

# diagnostics card at the top of the first column, and a link to it at the bottom of the page
rep("""  <div class="col">
    <section class="card">
      <h2>1. Photo</h2>""", """  <div class="col">
    <section class="card" id="diag" hidden style="border-color:var(--acc)">
      <h2>What happened last time <small>tap Copy log and paste it to Claude</small></h2>
      <pre id="diagTxt" style="white-space:pre-wrap;font-size:12px;line-height:1.35;max-height:320px;overflow:auto;margin:0"></pre>
      <div class="row" style="margin-top:8px"><button class="btn" id="diagCopy" type="button">Copy log</button><button class="btn" id="diagClear" type="button">Clear</button></div>
    </section>
    <section class="card">
      <h2>1. Photo</h2>""")
# lighter 3D detail on the phone (160 with 80,000 triangles froze a Vivo T1)
rep('''<input type="range" id="res" min="80" max="240" step="10" value="160">''', '''<input type="range" id="res" min="80" max="160" step="10" value="120">''')
rep("""      <h2>What runs where</h2>""", """      <h2>What runs where <button class="btn" id="diagShow" type="button" style="margin-left:auto;min-height:36px;padding:4px 10px;font-size:14px">Show log</button></h2>""")
rep("  try{MP.pose=await po('GPU')}catch{MP.pose=await po('CPU')}", "  MP.pose=await po('CPU')")

# 3. the TripoSR card, under the Claude card
rep("""    <section class="card">
      <h2>3. Showcase image</h2>""", """    <section class="card" id="trCard" hidden>
      <h2>Full 3D with TripoSR <small>runs on this phone</small></h2>
      <div class="row">
        <button class="btn p" id="trRun" type="button" disabled>Make full 3D</button>
        <select id="trRes" aria-label="Detail"><option value="96" selected>Fast</option><option value="128">Normal</option><option value="160">High</option></select>
        <button class="btn" id="trDl" type="button" hidden>Download TripoSR</button>
      </div>
      <div id="trBar" class="bar" hidden><i></i></div>
      <p class="out" id="trOut" role="status"></p>
      <p class="hint">Makes every side of the object, the back too, from one photo, using TripoSR (MIT licence) on this phone. Best for objects: toys, shoes, furniture, gadgets, food. For people and creatures, Build as: Person usually looks better.</p>
    </section>

    <section class="card">
      <h2>3. Showcase image</h2>""")

rep("/* ---------- export ---------- */", open(os.path.join(here, "triposr_card.js")).read() + "\n" + open(os.path.join(here, "diag_card.js")).read() + "\n/* ---------- export ---------- */")
rep("  makeClean();drawDepth();", "  makeClean();drawDepth();if(TR.on)trRefresh();")
# the app opens with the demo built without phone AI; the AI models load only when a photo is chosen (less memory at start)
rep("  if($('usePhoneAI').checked&&!PA.failed){", "  if($('usePhoneAI').checked&&!PA.failed&&!st.quickStart){")
rep("\ndemoLaptop();\n}\n</script>", "\nst.quickStart=true;demoLaptop();st.quickStart=false;\n}\n</script>")
open(os.path.join(www, "index.html"), "w").write(s)
print("www ready:", sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(assets) for f in fs) // 1_000_000, "MB of assets")
