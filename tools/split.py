"""Cut the TripoSR encoder into small pieces that the phone loads one at a time.

Loading the whole 440 MB encoder at once made the phone run out of memory. Here every ViT group and every
transformer block becomes its own small .onnx file. The phone loads one piece, runs it, frees it, then loads
the next, so only about 25 MB of weights are in memory at any time.

usage: python split.py encoder_q8.onnx out_dir
writes out_dir/p00.onnx ... and out_dir/parts.json (order, inputs, outputs, when each tensor can be freed)
"""
import json, os, re, sys
import onnx
from onnx import helper, shape_inference

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
m = onnx.load(src)
m = shape_inference.infer_shapes(m)
g = m.graph
VIT_GROUP = 3


def stage_of(name):
    """Pieces in order: 0 = everything before the ViT layers, 1..4 = ViT layers in groups,
    5 = between ViT and the blocks, 6..21 = one per transformer block, 22 = everything after."""
    r = re.search(r"/encoder/layer\.(\d+)/", name)
    if r: return 1 + int(r.group(1)) // VIT_GROUP
    r = re.search(r"/transformer_blocks\.(\d+)/", name)
    if r: return 6 + int(r.group(1))
    return None


nodes = list(g.node)
producer = {o: i for i, n in enumerate(nodes) for o in n.output}
consumers = {}
for i, n in enumerate(nodes):
    for t in n.input:
        if t: consumers.setdefault(t, []).append(i)
st = [stage_of(n.name) for n in nodes]
# other nodes go by name, or else follow their inputs (the graph is in run order). Constants are handled below.
def by_name(n):
    if "/image_tokenizer/model/embeddings" in n: return 0
    if "/image_tokenizer/model/layernorm" in n or "/pooler" in n: return 4
    if n.startswith("/tokenizer/") or "/backbone/norm" in n or "/backbone/proj_in" in n: return 5
    if "/backbone/proj_out" in n or "/post_processor/" in n: return 22
    return None
for i, n in enumerate(nodes):
    if n.op_type == "Constant": st[i] = -1; continue
    if st[i] is None: st[i] = by_name(n.name)
    if st[i] is None:
        ins = [st[producer[t]] for t in n.input if t in producer and st[producer[t]] is not None and st[producer[t]] >= 0]
        st[i] = max(ins) if ins else 0

# a constant used by several stages is copied into each (it is small)
const_nodes = {i for i, n in enumerate(nodes) if n.op_type == "Constant"}
part_nodes = {}
for i, n in enumerate(nodes):
    if i in const_nodes: continue
    part_nodes.setdefault(st[i], []).append(i)
for i in const_nodes:
    users = {st[j] for o in nodes[i].output for j in consumers.get(o, [])}
    for s in users or {0}:
        part_nodes.setdefault(s, []).append(i)

order = sorted(part_nodes)
for s in order: part_nodes[s].sort()
# check every node comes after what it needs
where = {}
for s in order:
    for i in part_nodes[s]:
        for o in nodes[i].output: where.setdefault(o, s)
for s in order:
    for i in part_nodes[s]:
        for t in nodes[i].input:
            if t and t in where and where[t] > s and nodes[producer[t]].op_type != "Constant":
                raise SystemExit(f"{nodes[i].name} in part {s} needs {t} from later part {where[t]}")

vi = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
init_by = {t.name: t for t in g.initializer}
graph_out = {o.name for o in g.output}
manifest, last_use = [], {}
for k, s in enumerate(order):
    own = set()
    for i in part_nodes[s]: own.update(nodes[i].output)
    need = []
    for i in part_nodes[s]:
        for t in nodes[i].input:
            if t and t not in own and t not in init_by and t not in need: need.append(t)
    for t in need: last_use[t] = k
    give = []
    later = [i for s2 in order[k + 1:] for i in part_nodes[s2]]
    later_in = {t for i in later for t in nodes[i].input}
    for i in part_nodes[s]:
        for o in nodes[i].output:
            if (o in later_in and nodes[i].op_type != "Constant") or o in graph_out: give.append(o)
    inits_used = sorted({t for i in part_nodes[s] for t in nodes[i].input if t in init_by})
    graph = helper.make_graph([nodes[i] for i in part_nodes[s]], f"part{k}",
                              [vi[t] for t in need], [vi[t] for t in give], [init_by[t] for t in inits_used])
    pm = helper.make_model(graph, opset_imports=m.opset_import, ir_version=m.ir_version)
    name = f"p{k:02d}.onnx"
    onnx.save(pm, os.path.join(out, name))
    manifest.append({"file": name, "in": need, "out": give, "bytes": os.path.getsize(os.path.join(out, name))})
for k, p in enumerate(manifest):
    p["free"] = [t for t, last in last_use.items() if last == k]   # inputs no later piece needs
for p in manifest:
    for t in p["in"] + p["out"]:
        tt = vi[t].type.tensor_type
        p.setdefault("types", {})[t] = {1: "float", 7: "int64"}.get(tt.elem_type, str(tt.elem_type))
json.dump({"input": g.input[0].name, "output": g.output[0].name, "parts": manifest}, open(os.path.join(out, "parts.json"), "w"), indent=1)
for k, p in enumerate(manifest):
    print(k, p["file"], round(p["bytes"] / 1e6, 1), "MB  in:", [x[-40:] for x in p["in"]], " out:", [x[-40:] for x in p["out"]])
