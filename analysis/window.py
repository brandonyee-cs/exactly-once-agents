import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def timings(L):
    rows = [json.loads(l) for l in (ROOT / "results" / f"e6_nokill_L{L}.jsonl").read_text().splitlines()]
    out = {}
    for d in sorted({r["design"] for r in rows}):
        t = [x for r in rows if r["design"] == d for x in r["timings"]]
        g = lambda k: float(np.median([x[k] for x in t if x.get(k) is not None])) if any(x.get(k) is not None for x in t) else None
        out[d] = {k: g(k) for k in ("decide", "send", "effect", "persist", "vis", "send_gap")}
        out[d]["step"] = float(np.median([x["decide"] + x["effect"] + x["persist"] for x in t]))
        for k, name in (("vis", "mean_vis"), ("send_gap", "mean_send_gap")):
            v = [x[k] for x in t if x.get(k) is not None]
            out[d][name] = float(np.mean(v)) if v else None
        out[d]["p99_persist"] = float(np.percentile([x["persist"] for x in t], 99))
        out[d]["mean_step"] = float(np.mean([x["decide"] + x["effect"] + x["persist"] for x in t]))
    return out


def predict(L):
    t = timings(L)
    p = {}
    for d in ("D1", "D2a"):
        p[d] = t[d]["vis"] / t[d]["mean_step"]
    p["D2b_lost"] = t["D2b"]["send_gap"] / t["D2b"]["mean_step"]
    return p


def predict_mm(L):
    """Post hoc estimator: mean window over mean step. The committed held-out predictions use predict() (median window over mean step)."""
    t = timings(L)
    p = {}
    for d in ("D1", "D2a"):
        p[d] = t[d]["mean_vis"] / t[d]["mean_step"]
    p["D2b_lost"] = t["D2b"]["mean_send_gap"] / t["D2b"]["mean_step"]
    return p


if __name__ == "__main__":
    for L in (0, 20, 200):
        print(L, predict(L))
