import json, sys
from pathlib import Path
import numpy as np
from inject.killer import run_pool, ROOT
from replay.capture import GGUF

WORK = Path.home() / "resume-projects/_work_eo"


def specs_for(designs, n, capture, threads, tag, temp=0.0, seed_base=0):
    recs = json.loads(Path(capture).read_text())
    sel = [i for i, r in enumerate(recs) if 5 <= r["step"] <= 8][:n]
    root = WORK / tag
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for d in designs:
        for i in sel:
            r = recs[i]
            j, s = r["slice"], r["step"]
            sl = [x for x in recs if x["slice"] == j]
            outs = [[x["tool"], x["title"]] for x in sl][:s + 1]
            rq = root / f"req_{j}.json"
            rq.write_text(json.dumps(r["requests"]))
            rc = root / f"rec_{j}.json"
            rc.write_text(json.dumps({"outputs": [[x["tool"], x["title"]] for x in sl]}))
            out.append(dict(design=d, mode="point", crash_at=f"svc_after_commit:{s}", run_id=f"e4_{d}_{i}", steps=s + 1, requests=str(rq), recorded=str(rc),
                            recorded_upto=s + 1, recorded_upto_restart=s, policy="scripted", policy_restart="llm", backend="llamacpp", threads=threads,
                            gguf=GGUF, L=0, seed=i, intended=outs, idx=i, slice=j, step=s, temp=temp, seed_policy=seed_base + i))
    return out, root


if __name__ == "__main__":
    n = int(sys.argv[1])
    workers = int(sys.argv[2])
    threads = int(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "greedy"
    cap = {"greedy": "capture_llama.json", "sample": "capture_llama_t07.json", "open": "capture_open_llama.json", "openre": "capture_open_reprefill.json"}[mode]
    import os
    if mode in ("open", "openre"):
        os.environ["AGENT_TASK"] = "open"
    temp, sb = (0.7, 7000) if mode == "sample" else (0.0, 0)
    designs = ["D1", "D3h", "D3s", "D4"]
    specs, root = specs_for(designs, n, str(ROOT / "results" / cap), threads, {"greedy": "e4", "sample": "e4s", "open": "e4o", "openre": "e4r"}[mode], temp, sb)
    rng = np.random.default_rng(0)
    rng.shuffle(specs)
    run_pool(specs, 0, workers, root, ROOT / "results" / {"greedy": "e4.jsonl", "sample": "e4s.jsonl", "open": "e4o.jsonl", "openre": "e4r.jsonl"}[mode])
    print("e4", mode, "done", len(specs), flush=True)
