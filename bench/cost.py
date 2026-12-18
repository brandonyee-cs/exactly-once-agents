import json, sys
from pathlib import Path
import numpy as np
from inject.killer import run_pool, make_requests, ROOT

WORK = Path.home() / "resume-projects/_work_eo/cost"
DESIGNS = ["D0", "D1", "D2a", "D2b", "D3h", "D3s", "D4"]


def main(Ls=((0, 100), (20, 60), (200, 30)), recovery=True):
    WORK.mkdir(parents=True, exist_ok=True)
    H = 20
    for L, n in Ls:
        specs = [dict(design=d, mode="none", run_id=f"c{L}_{d}_{i}", steps=H, requests=make_requests(WORK, i, H), L=L, seed=i) for d in DESIGNS for i in range(n)]
        run_pool(specs, L, 4, WORK, ROOT / "results" / f"e6_nokill_L{L}.jsonl")
    if not recovery:
        return
    specs = [dict(design=d, mode="point", crash_at="after_checkpoint:10", run_id=f"r_{d}_{i}", steps=H, requests=make_requests(WORK, i, H), L=0, seed=i)
             for d in DESIGNS for i in range(40)]
    run_pool(specs, 0, 4, WORK, ROOT / "results" / "e6_recovery.jsonl")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "holdout":
        main(((60, 60),), False)
    else:
        main()
