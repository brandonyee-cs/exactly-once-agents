import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def cp_upper(k, n, alpha=0.05):
    return 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k)) if n else np.nan


def load(name):
    rows = [json.loads(l) for l in (ROOT / "results" / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


def summarize(df, by):
    d = df[df.killed & ~df.pre_start]
    rows = []
    for key, g in d.groupby(by):
        n = len(g)
        r = dict(zip(by if isinstance(by, list) else [by], key if isinstance(key, tuple) else [key]))
        r["n"] = n
        for f in ("duplicate", "lost", "divergent", "exact"):
            k = int(g[f].sum())
            lo, hi = wilson(k, n)
            r[f] = k / n
            r[f + "_lo"], r[f + "_hi"] = lo, hi
            r[f + "_k"] = k
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    name = sys.argv[1]
    df = load(name)
    print("trials", len(df), "killed", int(df.killed.sum()), "pre_start", int(df.pre_start.sum()), "no_crash", int((~df.killed).sum()))
    by = ["design", "L"] if "L" in df and df.L.nunique() > 1 else ["design"]
    pd.set_option("display.width", 200)
    s = summarize(df, by)
    print(s[by + ["n", "duplicate", "lost", "divergent", "exact", "duplicate_k", "lost_k"]].to_string(float_format=lambda x: f"{x:.3f}"))
