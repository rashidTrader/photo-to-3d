"""Run a folder (with run.py) as a Kaggle notebook on GPU, wait for it, download its output.
usage: python kaggle/submit.py <folder> <slug> <outdir> [max_minutes]"""
import json, os, subprocess, sys, time, shutil
folder, slug, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
max_min = int(sys.argv[4]) if len(sys.argv) > 4 else 60
def k(*a, check=True):
    r = subprocess.run(["kaggle", *a], capture_output=True, text=True)
    if check and r.returncode: print(r.stdout, r.stderr); raise SystemExit(f"kaggle {' '.join(a)} failed")
    return r.stdout
user = os.environ.get("KAGGLE_USERNAME") or json.loads(k("config", "view", "--json", check=False) or "{}").get("username")
if not user:
    out = k("config", "view", check=False); print(out)
    for line in out.splitlines():
        if "username" in line: user = line.split(":", 1)[1].strip()
print("Kaggle user:", user)
work = f"/tmp/kernel-{slug}"; shutil.rmtree(work, ignore_errors=True); shutil.copytree(folder, work)
json.dump({"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, open(f"{work}/kernel-metadata.json", "w"))
out = k("kernels", "push", "-p", work); print(out)
if "error" in out.lower(): raise SystemExit("Kaggle refused the job: " + out.strip())
t0 = time.time()
while True:
    time.sleep(30)
    st = k("kernels", "status", f"{user}/{slug}", check=False).strip(); print(f"{(time.time()-t0)/60:.1f} min:", st[-120:])
    if any(w in st.lower() for w in ("complete", "error", "cancel")): break
    if time.time() - t0 > max_min * 60: print("still running, stop waiting"); break
os.makedirs(outdir, exist_ok=True)
print(k("kernels", "output", f"{user}/{slug}", "-p", outdir, check=False)[-2000:])
