import json, sys, time
from pathlib import Path
import numpy as np
from inject.killer import run_pool, make_requests, ROOT

DESIGNS = ["D0", "D1", "D2a", "D2b", "D3h", "D3s", "D4"]
POINTS = ["after_decide", "after_intent_fsync", "after_send", "svc_after_commit", "after_effect_ack", "after_checkpoint"]
RES = ROOT / "results"
WORK = Path.home() / "resume-projects/_work_eo"


def calibrate(L, designs, H, workers, tag):
    root = WORK / f"calib_{tag}_L{L}"
    root.mkdir(parents=True, exist_ok=True)
    req = make_requests(root, 12345, H)
    specs = [dict(design=d, mode="none", run_id=f"cal_{d}_{L}_{i}", steps=H, requests=req, L=L, seed=i) for d in designs for i in range(5)]
    out = RES / f"calib_{tag}_L{L}.jsonl"
    out.unlink(missing_ok=True)
    run_pool(specs, L, workers, root, out)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    return {d: float(np.median([r["run_time"] for r in rows if r["design"] == d])) for d in designs}


def uniform_specs(design, L, H, n, tref, seed0, root, policy_kw=None):
    out = []
    for i in range(n):
        seed = seed0 + i
        off = float(np.random.default_rng(seed).uniform(0, 0.95 * tref))
        out.append(dict(design=design, mode="uniform", offset=off, run_id=f"u_{design}_L{L}_{seed}", steps=H, requests=make_requests(root, seed, H), L=L, seed=seed, **(policy_kw or {})))
    return out


def run_uniform(name, designs, L, H, n, workers, seed0=0):
    root = WORK / name
    root.mkdir(parents=True, exist_ok=True)
    tref = calibrate(L, designs, H, workers, name)
    specs = [s for d in designs for s in uniform_specs(d, L, H, n, tref[d], seed0, root)]
    rng = np.random.default_rng(0)
    rng.shuffle(specs)
    t = time.time()
    run_pool(specs, L, workers, root, RES / f"{name}.jsonl")
    print(name, "L", L, "done", len(specs), "trials in", round(time.time() - t), "s", tref, flush=True)
    return tref


def run_points(name, designs, L, H, steps_per, workers, seed0=0):
    root = WORK / name
    root.mkdir(parents=True, exist_ok=True)
    specs = []
    for d in designs:
        for pt in POINTS:
            for i in range(steps_per):
                seed = seed0 + i
                step = int(np.random.default_rng(seed + 1000).integers(1, H - 1))
                specs.append(dict(design=d, mode="point", crash_at=f"{pt}:{step}", run_id=f"p_{d}_{pt}_{seed}", steps=H,
                                  requests=make_requests(root, seed, H), L=L, seed=seed, point=pt))
    run_pool(specs, L, workers, root, RES / f"{name}.jsonl")
    print(name, "done", len(specs), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    if cmd == "k1":
        run_uniform("k1", ["D0", "D1", "D2a", "D2b", "D3h", "D4"], 20, 20, 200, W)
    elif cmd == "e1":
        for L, n in ((20, 1000), (0, 500), (200, 300)):
            run_uniform("e1", DESIGNS, L, 20, n, W, seed0=0)
    elif cmd == "e8":
        run_uniform("e8", ["D1", "D2a", "D2b", "D4"], 60, 20, 600, W, seed0=50000)
    elif cmd == "e2":
        run_points("e2", DESIGNS, 20, 20, 40, W)
