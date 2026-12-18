import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from analysis.rates import wilson, cp_upper

ROOT = Path(__file__).resolve().parents[1]
CONDS = {
    "llama": [("R0", "fresh process, cold cache, same threads"), ("R5", "fresh process, cold cache, repeat"), ("R1", "cold cache, 2 threads"), ("R2", "cold cache, 1 thread"),
              ("R3", "cold cache, batch 32"), ("R4", "fresh process, warm KV rebuilt"), ("S0", "sampling at T=0.7, new seed on restart"), ("Q4", "restart on 4-bit weights")],
    "hf": [("T0", "cold cache, same threads"), ("T1", "cold cache, 1 thread"), ("T2", "cold cache, batched with 3 prompts"), ("T3", "fresh process, warm KV rebuilt"), ("X1", "different engine (transformers, no grammar)")],
}


def load(backend):
    rows = []
    pre = "llama" if backend == "llama" else "hf"
    for c, desc in CONDS[backend]:
        p = ROOT / "results" / f"e3_{pre}_{c}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for r in d["rows"]:
            r["cond"], r["desc"] = c, desc
            rows.append(r)
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    for c, g in df.groupby("cond", sort=False):
        n = len(g)
        k = int(g.tool_call_differs.sum())
        kl = int((~g.logits_bitwise_equal).sum())
        lo, hi = wilson(k, n)
        out.append(dict(cond=c, desc=g.desc.iloc[0], n=n, tool_call_diff=k, rate=k / n, lo=lo, hi=hi, cp_upper=cp_upper(k, n), logit_mismatch=kl, logit_rate=kl / n,
                        max_abs_logit=float(g.max_abs_logit_diff.max()), median_first_diff=float(g.first_diff_char.dropna().median()) if g.first_diff_char.notna().any() else np.nan))
    return pd.DataFrame(out)


if __name__ == "__main__":
    for b in ("llama", "hf"):
        df = load(b)
        if len(df):
            print(b)
            print(summarize(df).to_string(float_format=lambda x: f"{x:.4f}"))
