"""Merge the outputs of several Kaggle runs into one folder: <out>/<model>/<uid>.glb and one times.json
(later runs win for the same model and object). usage: merge_outputs.py <out> <run dir>..."""
import sys, os, json, shutil, glob
out = sys.argv[1]; os.makedirs(out, exist_ok=True); times = {}
for run in sys.argv[2:]:
    d = f"{run}/out" if os.path.isdir(f"{run}/out") else run
    if os.path.exists(f"{d}/times.json"):
        for m, items in json.load(open(f"{d}/times.json")).items():
            times.setdefault(m, {}).update(items)
    for f in glob.glob(f"{d}/*/*.glb"):
        m = os.path.basename(os.path.dirname(f)); os.makedirs(f"{out}/{m}", exist_ok=True); shutil.copy(f, f"{out}/{m}/")
json.dump(times, open(f"{out}/times.json", "w"))
print({m: len(glob.glob(f"{out}/{m}/*.glb")) for m in sorted(os.listdir(out)) if os.path.isdir(f"{out}/{m}")})
