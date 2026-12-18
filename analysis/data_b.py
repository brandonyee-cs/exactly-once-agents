import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.rates import wilson, cp_upper
from analysis.e3 import load as load3, summarize as summ3

ROOT = Path(__file__).resolve().parents[1]


def jl(name):
    p = ROOT / "results" / f"{name}.jsonl"
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()]) if p.exists() else pd.DataFrame()


def e4_table(name):
    df = jl(name)
    out = {}
    for d, g in df.groupby("design"):
        n = len(g)
        row = {"n": n}
        for f in ("duplicate", "divergent", "exact", "lost"):
            k = int((g.outcome == f).sum())
            lo, hi = wilson(k, n)
            row[f] = (k, k / n, lo, hi)
        out[d] = row
    return out


def e3_rate(cond, backend="llama"):
    df = load3(backend)
    g = df[df.cond == cond]
    if not len(g):
        return None
    n = len(g)
    k = int(g.tool_call_differs.sum())
    lo, hi = wilson(k, n)
    return {"n": n, "k": k, "rate": k / n, "lo": lo, "hi": hi, "cp": cp_upper(k, n), "logit_mm": int((~g.logits_bitwise_equal).sum()), "max_abs": float(g.max_abs_logit_diff.max())}


def margins():
    p = ROOT / "results" / "e3_hf_T0.json"
    d = json.loads(p.read_text())["rows"]
    d = [r for r in d if r.get("min_margin") is not None]
    return d


def file_rows(path):
    p = ROOT / "results" / path
    if not p.exists():
        return None
    rows = json.loads(p.read_text())["rows"]
    n = len(rows)
    k = sum(bool(r["tool_call_differs"]) for r in rows)
    lo, hi = wilson(k, n)
    fd = [r["first_diff_char"] for r in rows if r["tool_call_differs"] and r["first_diff_char"] is not None]
    return {"n": n, "k": k, "rate": k / n, "lo": lo, "hi": hi, "cp": cp_upper(k, n), "logit_mm": sum(not r["logits_bitwise_equal"] for r in rows),
            "med_first": float(np.median(fd)) if fd else None}


def e4_open(name="e4o"):
    df = jl(name)
    if not len(df):
        return None
    k = df[df.killed]
    out = {"n_all": len(df), "n_killed": len(k), "collisions": int((~df.killed & (df.outcome == "lost")).sum())}
    col = df[~df.killed & (df.outcome == "lost")]
    out["coll_by_design"] = {d: int(len(g)) for d, g in col.groupby("design")}
    out["n_by_design_all"] = {d: int(len(g)) for d, g in df.groupby("design")}
    out["coll_slices"] = int(col.slice.nunique()) if len(col) else 0
    for d, g in k.groupby("design"):
        n = len(g)
        row = {"n": n}
        for f in ("duplicate", "divergent", "exact", "lost"):
            c = int((g.outcome == f).sum())
            lo, hi = wilson(c, n)
            row[f] = (c, c / n, lo, hi)
        out[d] = row
    return out


def cluster_ci(path, field="tool_call_differs", B=20000, seed=0):
    """Percentile bootstrap that resamples whole slices (sequences) and keeps their prompts together."""
    rows = json.loads((ROOT / "results" / path).read_text())["rows"]
    by = {}
    for r in rows:
        by.setdefault(r["slice"], []).append(bool(r[field]))
    sl = list(by)
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(B):
        pick = rng.integers(0, len(sl), len(sl))
        k = sum(sum(by[sl[i]]) for i in pick)
        n = sum(len(by[sl[i]]) for i in pick)
        est.append(k / n)
    lo, hi = np.percentile(est, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi), "n_slices": len(sl), "slices_changed": sum(any(v) for v in by.values())}
