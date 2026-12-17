"""Smoke test before a big run: the round-1 job on 2 objects per model, with a 25-minute budget."""
import os, urllib.request, runpy
os.environ["BENCH_LIMIT"] = "2"; os.environ["BENCH_BUDGET_MIN"] = "25"
urllib.request.urlretrieve("https://raw.githubusercontent.com/rashidTrader/photo-to-3d/main/model/kaggle/round1/run.py", "/kaggle/working/round1_run.py")
runpy.run_path("/kaggle/working/round1_run.py", run_name="__main__")
