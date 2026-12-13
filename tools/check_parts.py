"""Run the pieces one after another (load, run, free), like the phone does, and compare with the whole encoder."""
import json, sys, time, resource, subprocess, numpy as np, onnxruntime as ort
full, parts = sys.argv[1], sys.argv[2]
if len(sys.argv) > 3:  # child: run one way and report the peak memory of this process
    which = sys.argv[3]
    o = ort.SessionOptions(); o.enable_cpu_mem_arena = False; o.enable_mem_pattern = False; o.intra_op_num_threads = 4
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    x = np.random.RandomState(0).rand(1, 3, 512, 512).astype(np.float32); t0 = time.time()
    if which == "full":
        y = ort.InferenceSession(full, o, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0]
    else:
        d = json.load(open(f"{parts}/parts.json")); live = {d["input"]: x}
        for p in d["parts"]:
            s = ort.InferenceSession(f"{parts}/{p['file']}", o, providers=["CPUExecutionProvider"])
            r = s.run(p["out"], {k: live[k] for k in p["in"]}); del s
            for k in p["free"]: live.pop(k, None)
            live.update(zip(p["out"], r))
        y = live[d["output"]]
    np.save(f"/tmp/{which}.npy", y)
    print(json.dumps({"s": round(time.time() - t0, 1), "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}))
    sys.exit()
res = {w: json.loads(subprocess.run([sys.executable, __file__, full, parts, w], capture_output=True, text=True, check=True).stdout) for w in ["full", "parts"]}
a, b = np.load("/tmp/full.npy").ravel(), np.load("/tmp/parts.npy").ravel()
res["corr"] = float(np.corrcoef(a, b)[0, 1]); print(json.dumps(res))
assert res["corr"] > 0.999, "pieces do not match the whole encoder"
