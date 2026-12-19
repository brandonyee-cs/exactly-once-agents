import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.rates import load, summarize, wilson, cp_upper
from analysis.e3 import load as load3, summarize as summ3, CONDS
from analysis.window import predict, predict_mm, timings

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
DES = ["D0", "D1", "D2a", "D2b", "D3h", "D3s", "D4"]
NAMES = {"D0": "No checkpoint", "D1": "End-of-step snapshot", "D2a": "Write-ahead log, at-least-once", "D2b": "Write-ahead log, at-most-once",
         "D3h": "Content-hash key", "D3s": "Step-scoped key", "D4": "Journal of model output"}
PTS = ["after_decide", "after_intent_fsync", "after_send", "svc_after_commit", "after_effect_ack", "after_checkpoint"]
PTN = ["decide", "intent", "send", "commit", "ack", "snapshot"]
F = {}
N = {}
OBS = {}


def pct(x, d=1):
    return f"{max(100 * x, 0):.{d}f}"


def table1():
    df = load("e1")
    s = summarize(df[df.L == 20], ["design"]).set_index("design")
    rows = []
    for d in DES:
        r = s.loc[d]
        cell = lambda f: f"{pct(r[f])} ({pct(r[f + '_lo'])}, {pct(r[f + '_hi'])})"
        rows.append(f"{d} & {NAMES[d]} & {int(r['n'])} & {cell('exact')} & {cell('duplicate')} & {cell('lost')} \\\\")
        N[f"e1_{d}_dup"] = pct(r["duplicate"], 0)
        N[f"e1_{d}_lost"] = pct(r["lost"], 0)
    F["table1"] = "\n".join(rows)
    N["e1_trials"] = f"{len(df):,}"
    N["e1_killed"] = f"{int(df.killed.sum()):,}"
    N["e1_prestart"] = f"{int(df.pre_start.sum())}"


def fig_heat():
    df = load("e2")
    df["pt"] = df.crash_at.str.split(":").str[0]
    col = {"exact": "okE", "duplicate": "okD", "lost": "okL", "divergent": "okV"}
    out = []
    for i, d in enumerate(DES):
        for j, p in enumerate(PTS):
            g = df[(df.design == d) & (df.pt == p)]
            top = g.outcome.value_counts()
            o = top.index[0]
            k = int(top.iloc[0])
            frac = k / len(g)
            out.append(f"\\fill[{col[o]}] ({j},{-i}) rectangle ++(1,-1);")
            if frac < 1:
                out.append(f"\\node[font=\\scriptsize] at ({j + .5},{-i - .5}) {{{k}/{len(g)}}};")
    for i, d in enumerate(DES):
        out.append(f"\\node[anchor=east,font=\\small] at (0,{-i - .5}) {{{d}}};")
    for j, p in enumerate(PTN):
        out.append(f"\\node[anchor=south,font=\\small] at ({j + .5},0.05) {{{p}}};")
    F["fig_heat"] = "\n".join(out)
    N["e2_trials"] = f"{len(df):,}"


def fig_window():
    df = load("e1")
    s = summarize(df, ["design", "L"]).set_index(["design", "L"])
    pts = []
    for L in (0, 20, 200):
        p = predict(L)
        for key, d, f, mk in (("D1", "D1", "duplicate", "square*"), ("D2a", "D2a", "duplicate", "triangle*"), ("D2b_lost", "D2b", "lost", "*")):
            r = s.loc[(d, L)]
            pts.append((key, L, p[key], r[f], r[f + "_lo"], r[f + "_hi"]))
    F["fig_window"] = {k: [(L, x, y, lo, hi) for kk, L, x, y, lo, hi in pts if kk == k] for k in ("D1", "D2a", "D2b_lost")}
    err = [abs(y - x) for _, _, x, y, _, _ in pts]
    N["win_maxerr"] = pct(max(err), 0)
    N["win_meanerr"] = pct(float(np.mean(err)), 1)
    cov = [lo <= x <= hi for _, _, x, y, lo, hi in pts]
    N["win_cover"] = f"{sum(cov)} of {len(cov)}"
    rows = []
    for k, L, x, y, lo, hi in pts:
        rows.append((k, L, x, y, lo, hi))
    F["win_rows"] = rows
    # post hoc: mean window over mean step, same nine observations
    key2d = {"D1": ("D1", "duplicate"), "D2a": ("D2a", "duplicate"), "D2b_lost": ("D2b", "lost")}
    mm, cov2 = [], []
    for L in (0, 20, 200):
        p2 = predict_mm(L)
        for key, (d, f) in key2d.items():
            r = s.loc[(d, L)]
            mm.append(abs(r[f] - p2[key]))
            cov2.append(r[f + "_lo"] <= p2[key] <= r[f + "_hi"])
    N["ph_meanerr"] = pct(float(np.mean(mm)), 1)
    N["ph_maxerr"] = pct(max(mm), 0)
    N["ph_cover"] = f"{sum(cov2)} of {len(cov2)}"
    N["ph_L0_over"] = pct(max(predict_mm(0)[k] - s.loc[(key2d[k][0], 0)][key2d[k][1]] for k in key2d), 0)
    cut = df[~((df.rows_at_kill == 20) & (df.outcome == "exact"))]
    s_in = summarize(cut, ["design", "L"]).set_index(["design", "L"])
    il_err, il_cov, il_pos = [], [], 0
    for L in (0, 20, 200):
        p_in = predict(L)
        for key, (d, f) in key2d.items():
            r = s_in.loc[(d, L)]
            il_err.append(abs(r[f] - p_in[key])); il_cov.append(r[f + "_lo"] <= p_in[key] <= r[f + "_hi"]); il_pos += int(r[f] > p_in[key])
    il_pe, il_pc = [], []
    for L in (0, 20, 200):
        p2 = predict_mm(L)
        for key, (d, f) in key2d.items():
            r_ = s_in.loc[(d, L)]
            il_pe.append(abs(r_[f] - p2[key])); il_pc.append(r_[f + "_lo"] <= p2[key] <= r_[f + "_hi"])
    # post hoc estimator against the original, per comparison
    key2d_ = key2d
    closer = 0
    for L in (0, 20, 200):
        po, pm = predict(L), predict_mm(L)
        for key, (d, f) in key2d_.items():
            ob = s.loc[(d, L)][f]
            closer += abs(ob - pm[key]) < abs(ob - po[key])
    N["ph_closer"] = str(closer)
    N["il_L0_over"] = pct(max(predict_mm(0)[k] - s_in.loc[(key2d[k][0], 0)][key2d[k][1]] for k in key2d), 0)
    N["il_ph_err"] = pct(float(np.mean(il_pe)), 1)
    N["il_ph_cover"] = f"{sum(il_pc)} of {len(il_pc)}"
    N["il_meanerr"] = pct(float(np.mean(il_err)), 1)
    N["il_cover"] = f"{sum(il_cov)} of {len(il_cov)}"
    N["il_pos"] = str(il_pos)
    N["il_dropped"] = f"{int((df.killed & ~df.pre_start).sum() - (cut.killed & ~cut.pre_start).sum()):,}"
    # alternative tail cut: drop every kill that left all 20 rows
    cut2 = df[df.rows_at_kill < 20]
    s2 = summarize(cut2, ["design", "L"]).set_index(["design", "L"])
    e2_, c2_ = [], []
    for L in (0, 20, 200):
        p_ = predict(L)
        for key, (d, f) in key2d.items():
            r_ = s2.loc[(d, L)]
            e2_.append(abs(r_[f] - p_[key])); c2_.append(r_[f + "_lo"] <= p_[key] <= r_[f + "_hi"])
    N["il_alt_err"], N["il_alt_cover"] = pct(float(np.mean(e2_)), 1), f"{sum(c2_)} of {len(c2_)}"
    # first-read comparison: the archived campaign that read the ledger immediately after recovery
    old_path = ROOT / "results" / "pre_settle" / "e1.jsonl"
    if old_path.exists():
        old = pd.read_json(old_path, lines=True)
        def rate(d_, design, L, col):
            g = d_[(d_.design == design) & (d_.L == L) & d_.killed & ~d_.pre_start]
            return 100 * float(g[col].mean()), len(g)
        N["old_d2b200"], N["new_d2b200"] = pct(rate(old, "D2b", 200, "lost")[0] / 100, 1), pct(rate(df, "D2b", 200, "lost")[0] / 100, 1)
        N["old_d2a200"], N["new_d2a200"] = pct(rate(old, "D2a", 200, "duplicate")[0] / 100, 1), pct(rate(df, "D2a", 200, "duplicate")[0] / 100, 1)
        N["old_d1200"], N["new_d1200"] = pct(rate(old, "D1", 200, "duplicate")[0] / 100, 1), pct(rate(df, "D1", 200, "duplicate")[0] / 100, 1)
    OBS.clear()
    for L in (20, 200):
        for key, (d, f) in key2d.items():
            OBS[(key, L)] = float(s.loc[(d, L)][f])
    # prestart sensitivity at L=0 and L=20 for the snapshot
    for L in (0, 20):
        g = df[(df.design == "D1") & (df.L == L) & df.killed]
        N[f"pre_D1_L{L}_ex"] = pct(float(g[~g.pre_start].duplicate.mean()), 1)
        N[f"pre_D1_L{L}_in"] = pct(float(g.duplicate.mean()), 1)
    N["pre_dup"] = str(int(df[df.pre_start].duplicate.sum()))
    N["e1_analysed"] = f"{int((df.killed & ~df.pre_start).sum()):,}"


def table_e3():
    for b, key in (("llama", "e3l"), ("hf", "e3h")):
        df = load3(b)
        if not len(df):
            continue
        s = summ3(df)
        rows = []
        for _, r in s.iterrows():
            ub = f"{pct(r.cp_upper)}"
            rows.append(f"{r['cond']} & {r.desc} & {int(r.n)} & {int(r.tool_call_diff)} & {ub} & {int(r.logit_mismatch)} & {r.max_abs_logit:.1e} \\\\")
        F["table_" + key] = "\n".join(rows)
        F["e3df_" + key] = s


def main():
    table1(); fig_heat(); fig_window(); table_e3()
    (PAPER / "frags.json").write_text(json.dumps({k: v for k, v in F.items() if isinstance(v, (str, dict, list))}, default=str, indent=1))
    (PAPER / "numbers.json").write_text(json.dumps(N, indent=1))
    print(json.dumps(N, indent=1))
    print(F["table1"])


if __name__ == "__main__":
    PAPER.mkdir(exist_ok=True)
    main()
