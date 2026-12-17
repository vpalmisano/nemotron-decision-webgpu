"""Compare WebGPU answers (bench/run.ts BENCH_OUT) with a golden file's answers."""
import json, sys
web = json.load(open(sys.argv[1])); gold = json.load(open(sys.argv[2]))
ref = {(c["request_index"], c["layout"]): c["answers"] for c in gold["cases"]}
worst = 0
diffs = []
flips = 0
quiet = "--quiet" in sys.argv
for r in web:
    want = ref.get((r["request"], r["layout"]))
    if want is None: continue
    for name, a in r["answers"].items():
        b = want[name]
        pa = a.get("probabilities") or {"true": a["noul"], "false": 1 - a["noul"]}
        pb = b.get("probabilities") or {"true": b["noul"], "false": 1 - b["noul"]}
        diff = max(abs(pa[k] - pb[k]) for k in pb)
        worst = max(worst, diff)
        diffs.append(diff)
        top = lambda p: max(p, key=p.get)
        same = "same" if top(pa) == top(pb) else "DIFFERENT"
        flips += same != "same"
        if quiet: continue
        print(f"req {r['request']} {r['layout'][:24]:24} {name:9} max|Δp|={diff:.3f} top={same:9} webgpu={json.dumps({k: round(v, 3) for k, v in pa.items()})} ref={json.dumps({k: round(v, 3) for k, v in pb.items()})}")
diffs.sort()
print(f"answers {len(diffs)}  mean |Δp| = {sum(diffs) / len(diffs):.4f}  p90 = {diffs[int(0.9 * (len(diffs) - 1))]:.3f}  "
      f"worst = {worst:.3f}  top-answer changes = {flips}")
