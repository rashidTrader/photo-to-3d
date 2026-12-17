"""Status of a Kaggle job; if finished, download its output. usage: python kaggle/fetch.py <slug> <outdir>
exit code 0 = finished and downloaded, 3 = still running."""
import os, sys, subprocess, json
slug, outdir = sys.argv[1], sys.argv[2]
def k(*a): r = subprocess.run(["kaggle", *a], capture_output=True, text=True); return r.stdout + r.stderr
user = None
for line in k("config", "view").splitlines():
    if "username" in line: user = line.split(":", 1)[1].strip()
st = k("kernels", "status", f"{user}/{slug}"); print(st.strip())
if "RUNNING" in st or "QUEUED" in st: sys.exit(3)
os.makedirs(outdir, exist_ok=True); print(k("kernels", "output", f"{user}/{slug}", "-p", outdir)[-1500:])
