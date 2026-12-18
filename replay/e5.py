import json, sys
from pathlib import Path
import numpy as np
from inject.killer import run_pool, ROOT
from replay.capture import GGUF

WORK = Path.home() / "resume-projects/_work_eo/e5"


def main(n, workers, H=6, L=200, threads=2):
    WORK.mkdir(parents=True, exist_ok=True)
    recs = json.loads((ROOT / "results" / "capture_llama.json").read_text())
    by = {}
    for r in recs:
        by.setdefault(r["slice"], []).append(r)
    specs = []
    for d in ("D1", "D3h", "D4"):
        for k in range(n):
            j = k % len(by)
            sl = by[j][:H]
            tref = sum(x["sec"] for x in sl) + H * (L / 1000 + 0.01)
            seed = 100 * (["D1", "D3h", "D4"].index(d)) + k
            off = float(np.random.default_rng(seed).uniform(0, 0.95 * tref))
            rq = WORK / f"req_{j}.json"
            rq.write_text(json.dumps(sl[0]["requests"]))
            specs.append(dict(design=d, mode="uniform", offset=off, run_id=f"e5_{d}_{k}", steps=H, requests=str(rq), L=L, seed=seed, policy="llm",
                              backend="llamacpp", threads=threads, gguf=GGUF, intended=[[x["tool"], x["title"]] for x in sl], slice=j))
    rng = np.random.default_rng(0)
    rng.shuffle(specs)
    run_pool(specs, L, workers, WORK, ROOT / "results" / "e5.jsonl")
    print("e5 done", len(specs), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
