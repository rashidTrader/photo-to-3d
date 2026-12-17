"""Offline test of the selector on round outputs: for each object, the selector picks one candidate (no true
shape used); then the judge's existing verdict for that candidate counts. Compares with each single model
and with the 'oracle' (best candidate by the true shape = the ceiling for picking).
usage: python eval_select.py <bench dir> <outputs dir with one folder per candidate> <results json per candidate...>"""
import json, os, sys, glob
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__)); import selector
bench, outs = sys.argv[1], sys.argv[2]
verdict = {}
for f in sys.argv[3:]:
    d = json.load(open(f)); name = d["summary"]["model"]
    verdict[name] = {r["uid"]: r for r in d["items"]}
names = sorted(verdict); index = json.load(open(f"{bench}/index.json"))
rows = []
for k, e in enumerate(index):
    uid = e["uid"]; img = Image.open(f"{bench}/{uid}/input.png")
    cands = {n: f"{outs}/{n}/{uid}.glb" for n in names if os.path.exists(f"{outs}/{n}/{uid}.glb")}
    if not cands: continue
    best, sc = selector.pick(cands, img)
    f05 = {n: verdict[n][uid]["f05"] for n in cands}
    rows.append(dict(uid=uid, pick=best, scores=sc, f05=f05, picked_pass=verdict[best][uid]["pass"],
                     oracle_pass=any(verdict[n][uid]["pass"] for n in cands)))
    print(k, uid[:10], best, {n: round(v, 2) for n, v in sc.items()}, f05, flush=True)
N = len(index)
summ = {n: round(100 * sum(verdict[n][e["uid"]]["pass"] for e in index) / N, 1) for n in names}
summ["selector"] = round(100 * sum(r["picked_pass"] for r in rows) / N, 1)
summ["oracle (ceiling)"] = round(100 * sum(r["oracle_pass"] for r in rows) / N, 1)
print(json.dumps(summ, indent=1)); json.dump({"accuracy_pct": summ, "items": rows}, open("select_results.json", "w"), indent=1)
