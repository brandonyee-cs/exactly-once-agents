import json, re, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import make_paper as mp
from analysis.data_b import jl, e4_table, e3_rate, margins, file_rows, e4_open, cluster_ci
from analysis.e3 import load as load3, summarize as summ3, CONDS
from analysis.window import predict, predict_mm, timings
from analysis import text_b as T
from analysis.rates import wilson, cp_upper

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
pct = lambda x, d=1: f"{100 * x:.{d}f}"


def e3_rows(backend, order):
    df = load3(backend)
    s = summ3(df).set_index("cond")
    rows = []
    for c in order:
        if c not in s.index:
            continue
        r = s.loc[c]
        rows.append(f"{c} & {r.desc} & {int(r.n)} & {int(r.tool_call_diff)} & {pct(r.cp_upper)} & {int(r.logit_mismatch)} \\\\")
    return rows


def summarize_ho(df):
    out = {}
    d = df[df.killed & ~df.pre_start]
    for des, g in d.groupby("design"):
        n = len(g)
        out[des] = {}
        for f in ("duplicate", "lost"):
            k = int(g[f].sum())
            lo, hi = wilson(k, n)
            out[des][f] = (k / n, lo, hi)
    return out


def main():
    mp.N.clear(); mp.F.clear()
    mp.table1(); mp.fig_heat(); mp.fig_window()
    N = mp.N
    nk = 0
    for L in (0, 20, 200):
        for l in (ROOT / "results" / f"e6_nokill_L{L}.jsonl").read_text().splitlines():
            nk += len(json.loads(l)["timings"] or [])
    N["n_nokill"] = f"{nk:,}"
    N["n_slices"] = str(len({r["slice"] for r in json.loads((ROOT / "results" / "e3o_R0.json").read_text())["rows"]}))
    r0 = e3_rate("R0")
    N["r0_n"] = str(r0["n"])
    N["r0_cp"] = f"{100 * r0['cp']:.1f}"
    from scipy.stats import beta as _b
    N["r0_cp38"] = f"{100 * _b.ppf(0.975, 1, int(N['n_slices'])):.0f}"
    for c, key in (("Q4", "q4"), ("S0", "s0")):
        r = e3_rate(c)
        N[f"{key}_k"], N[f"{key}_n"], N[f"{key}_rate"] = str(r["k"]), str(r["n"]), f"{100 * r['rate']:.0f}"
    hf = load3("hf")
    h0 = hf[hf.cond.isin(["T0", "T1", "T2"])]
    N["hf_maxabs"] = f"{h0.max_abs_logit_diff.max():.0e}".replace("e-0", "\\times 10^{-").replace("e-", "\\times 10^{-") + "}"
    N["hf_maxabs"] = "$" + N["hf_maxabs"] + "$"
    m = [r for r in margins()]
    N["margin_min"] = f"{min(r['min_margin'] for r in m):.2g}"
    N["margin_n"] = str(len(m))
    N["margin_ntok"] = f"{sum(r['n_tokens'] for r in m):,}"
    N["margin_lt3"] = str(sum(r["margins_lt_1e-3"] for r in m))
    mx = max(r["max_abs_logit_diff"] for r in m)
    N["margin_ratio"] = f"{min(r['min_margin'] for r in m) / mx:.0f}"
    cap = json.loads((ROOT / "results" / "capture_llama.json").read_text())
    N["llm_step"] = f"{np.median([c['sec'] for c in cap]):.0f}"
    pts = [(r["max_abs_logit_diff"], r["min_margin"]) for r in m if r["max_abs_logit_diff"] > 0 and r["min_margin"] > 0]
    mp.F["fig_margin"] = " ".join(f"({x:.3e},{y:.3e})" for x, y in pts)
    N["win_D1_L0"] = pct(predict(0)["D1"], 0)
    N["win_D1_L200"] = pct(predict(200)["D1"], 0)
    rows = sorted(mp.F["win_rows"], key=lambda t: -abs(t[3] - t[2]))[:2]
    nm = {"D1": "snapshot", "D2a": "at-least-once log", "D2b_lost": "at-most-once loss"}
    N["win_miss_dir"] = "and in both the observed window is wider than the one measured from uninterrupted steps" if all(t[3] > t[2] for t in rows) else "and they go in opposite directions"
    N["win_misses"] = " and ".join(f"the {nm[k]} at $L={L}$\\,ms ({100 * x:.0f} percent predicted, {100 * y:.0f} observed)" for k, L, x, y, lo, hi in rows)
    # window figure
    series = {"D1": ("NavyBlue", "square*"), "D2a": ("ForestGreen!70!black", "triangle*"), "D2b_lost": ("BurntOrange", "*")}
    out = []
    for k in ("D1", "D2a", "D2b_lost"):
        col, mk = series[k]
        co = " ".join(f"({x:.4f},{y:.4f}) += (0,{max(hi - y, 0):.4f}) -= (0,{max(y - lo, 0):.4f})" for _, x, y, lo, hi in mp.F["fig_window"][k])
        out.append(f"\\addplot+[only marks,mark={mk},mark size=2pt,color={col},mark options={{fill={col}}},error bars/.cd,y dir=both,y explicit] coordinates {{{co}}};")
    mp.F["fig_window"] = "\n".join(out)
    # e3 table
    rows = e3_rows("llama", ["R0", "R5", "R1", "R2", "R3", "R4", "Q4", "S0"]) + ["\\midrule"] + e3_rows("hf", ["T0", "T1", "T2", "T3"])
    mp.F["table_e3"] = "\n".join(rows)
    # e4 tables
    g, s4 = e4_table("e4"), e4_table("e4s")
    o, r = e4_open("e4o"), e4_open("e4r")
    NAME = {"D1": "Snapshot", "D3h": "Content-hash key", "D3s": "Step-scoped key", "D4": "Journal"}
    rows = []
    for d in ("D1", "D3h", "D3s", "D4"):
        cells = []
        for src in (g, s4, o, r):
            x = src[d]
            cells += [pct(x["duplicate"][1], 0), pct(x["divergent"][1], 0)]
        rows.append(f"{d} & {NAME[d]} & " + " & ".join(cells) + " \\\\")
    mp.F["table_e4"] = "\n".join(rows)
    N["e4_ns"] = f"{g['D1']['n']}, {s4['D1']['n']}, {max(o[d]['n'] for d in NAME)} and {max(r[d]['n'] for d in NAME)}"
    N["e4s_d3h_dup"] = pct(s4["D3h"]["duplicate"][1], 0)
    N["e4s_d3s_div"] = pct(s4["D3s"]["divergent"][1], 0)
    N["e4o_d3h_dup"] = pct(o["D3h"]["duplicate"][1], 0)
    N["e4o_d3s_div"] = pct(o["D3s"]["divergent"][1], 0)
    N["e4o_coll"], N["e4o_nall"] = str(o["collisions"]), str(o["n_all"])
    N["e4o_nh"] = str(o["n_by_design_all"]["D3h"])
    N["e4o_coll_sl"] = str(o["coll_slices"])
    N["e4r_coll"], N["e4r_nh"] = str(r["collisions"]), str(r["n_by_design_all"]["D3h"])
    N["e4_nh_o"], N["e4_nh_r"] = str(o["D3h"]["n"]), str(r["D3h"]["n"])
    cc = cluster_ci("e3o_R0.json")
    N["o_r0_clo"], N["o_r0_chi"] = f"{100 * cc['lo']:.0f}", f"{100 * cc['hi']:.0f}"
    N["o_r0_sl"], N["o_r0_slc"] = str(cc["n_slices"]), str(cc["slices_changed"])
    def pf(name):
        cap = json.loads((ROOT / "results" / name).read_text())
        return f"{np.median([c['prefill'] for c in cap if 5 <= c['step'] <= 8][:150]):.0f}"
    def ab(fn, key):
        d = json.loads((ROOT / "results" / fn).read_text())["rows"]
        N[f"{key}_n"] = str(len(d))
        N[f"{key}_kt"] = str(sum(bool(r["text_differs"]) for r in d))
        N[f"{key}_kc"] = str(sum(bool(r["tool_call_differs"]) for r in d))
        N[f"{key}_mm"] = str(sum(not r["logits_bitwise_equal"] for r in d))
        N[f"{key}_pct"] = f"{100 * sum(bool(r['text_differs']) for r in d) / len(d):.0f}"
    N["pf_tool"], N["pf_open"], N["pf_rp"] = pf("capture_llama.json"), pf("capture_open_llama.json"), pf("capture_open_reprefill.json")
    N["pf_ng"], N["pf_ngns"] = pf("capture_nogrammar.json"), pf("capture_nogrammar_nospace.json")
    ab("e3_nogrammar_R0.json", "ng"); ab("e3_nogrammar_nospace_R0.json", "ngns")
    if (ROOT / "results" / "e3_grammar_nospace_R0.json").exists():
        ab("e3_grammar_nospace_R0.json", "gns"); N["pf_gns"] = pf("capture_grammar_nospace.json")
    ab("e3o15_R0.json", "a15"); ab("e3o15_RP0.json", "a15rp")
    c15 = cluster_ci("e3o15_R0.json")
    N["a15_clo"], N["a15_chi"] = f"{100 * c15['lo']:.0f}", f"{100 * c15['hi']:.0f}"
    # open task and scale rows
    lab = {"R0": "Fresh process, cold cache", "R1": "Cold KV, 2 threads (reference used 3)", "R3": "Cold KV, batch 32", "Q4": "Restart on 4-bit weights",
           "X1": "transformers 32-bit, no grammar", "RP0": "Batch-cache reference, fresh process, cold cache"}
    rows = []
    for c, fn in (("R0", "e3o_R0.json"), ("R1", "e3o_R1.json"), ("R3", "e3o_R3.json"), ("Q4", "e3o_Q4.json"), ("X1", "e3o_X1.json"), ("RP0", "e3o_RP0.json")):
        x = file_rows(fn)
        if x:
            rows.append(f"{c} & {lab[c]} & {x['n']} & {x['k']} & {pct(x['cp'])} & {x['logit_mm']} \\\\")
            N[f"o_{c.lower()}_k"], N[f"o_{c.lower()}_n"], N[f"o_{c.lower()}_rate"] = str(x["k"]), str(x["n"]), f"{100 * x['rate']:.0f}"
            if c == "R0":
                N["o_med_first"] = f"{x['med_first']:.0f}"
    mp.F["table_open"] = "\n".join(rows)
    pts = [("tool", "Tool task, cold restart", "e3_llama_R0.json")] + [("open", lab2, fn) for lab2, fn in (("Open, fresh process", "e3o_R0.json"), ("Open, 2 threads", "e3o_R1.json"), ("Open, batch 32", "e3o_R3.json"),
           ("Open, 4-bit weights", "e3o_Q4.json"), ("Open, transformers", "e3o_X1.json"), ("Open, batch-cache reference", "e3o_RP0.json"))]
    ys, labs, ct, co = [], [], [], []
    rowsf = [(k, l, file_rows(fn)) for k, l, fn in pts]
    rowsf = [x for x in rowsf if x[2]]
    for i, (kind, l, r) in enumerate(rowsf):
        y = len(rowsf) - i
        ys.append(str(y)); labs.append("{" + f"{l} ({r['k']}/{r['n']})" + "}")
        c = f"({100 * r['rate']:.2f},{y}) += ({100 * (r['hi'] - r['rate']):.2f},0) -= ({100 * max(r['rate'] - r['lo'], 0):.2f},0)"
        (ct if kind == "tool" else co).append(c)
    mp.F["open_yt"], mp.F["open_yl"], mp.F["open_tool"], mp.F["open_open"] = ",".join(ys), ",".join(labs), " ".join(ct), " ".join(co)
    N["open_ymax"] = str(len(rowsf) + 0.6)
    lab15 = {"R0": "fresh process, cold cache", "R1": "cold cache, 2 threads (reference used 3)", "R3": "cold cache, batch 32"}
    b15 = []
    for c, fn in (("R0", "e3b_R0.json"), ("R1", "e3b_R1.json"), ("R3", "e3b_R3.json")):
        x = file_rows(fn)
        if x:
            b15.append(f"{c} & 1.5B model, {lab15[c]} & {x['n']} & {x['k']} & {pct(x['cp'])} & {x['logit_mm']} \\\\")
    if b15:
        mp.F["table_e3"] += "\n\\midrule\n" + "\n".join(b15)
    dv = json.loads((ROOT / "results" / "decode_vs_prefill.json").read_text())
    N["dvp_tool_med"], N["dvp_tool_max"] = f"{np.median([x['prefix_vs_tail1'] for x in dv['tool']]):.2f}", f"{max(x['prefix_vs_tail1'] for x in dv['tool']):.2f}"
    N["dvp_open_med"], N["dvp_open_max"] = f"{np.median([x['prefix_vs_tail1'] for x in dv['open']]):.2f}", f"{max(x['prefix_vs_tail1'] for x in dv['open']):.2f}"
    fl = sum(x["argmax_flip_tail"] for t in dv.values() for x in t)
    N["dvp_flips"] = f"{fl} of {sum(len(t) for t in dv.values())}"
    # held-out window check
    pr = json.loads((ROOT / "results" / "holdout_prediction.json").read_text())["prediction"]
    ho = jl("e8")
    hs = summarize_ho(ho)
    N["hold_trials"] = f"{len(ho):,}"
    parts = []
    inside = 0
    errs = []
    for d, k, f_ in (("D1", "D1", "duplicate"), ("D2a", "D2a", "duplicate"), ("D2b", "D2b_lost", "lost")):
        x = hs[d][f_]
        parts.append(f"{100 * pr[k]:.0f} against {100 * x[0]:.0f} percent for the {mp.NAMES[d].lower()}" if d != "D2b" else f"{100 * pr[k]:.1f} against {100 * x[0]:.1f} percent for the at-most-once loss")
        inside += x[1] <= pr[k] <= x[2]
        errs.append(abs(x[0] - pr[k]))
    N["holdout_par"] = (f"We also checked the model at a latency that it had not seen. We measured the timings at $L=60$\\,ms, wrote the predicted rates to a file that was committed before any kill, and then ran {N['hold_trials']} kill trials over the snapshot, both logs and the journal. "
                        f"The predicted and observed rates were {parts[0]}, {parts[1]}, and {parts[2]}. Only {inside} of the three predictions {'falls' if inside == 1 else 'fall'} inside the Wilson interval, the mean absolute error is {100 * np.mean(errs):.1f} percentage points, and the journal was exact in every trial. "
                        f"All three predictions are below the observed rates, so the window that a kill meets is slightly wider than the one measured in uninterrupted steps.")
    # post hoc checks on the held-out latency
    p2 = predict_mm(60)
    ph_in, ph_err = 0, []
    for d, k, f_ in (("D1", "D1", "duplicate"), ("D2a", "D2a", "duplicate"), ("D2b", "D2b_lost", "lost")):
        x = hs[d][f_]
        ph_in += x[1] <= p2[k] <= x[2]
        ph_err.append(abs(x[0] - p2[k]))
    N["ho_ph_in"] = str(ph_in)
    N["ho_ph_err"] = f"{100 * float(np.mean(ph_err)):.1f}"
    ibe = []
    for d, k, f_ in (("D1", "D1", "duplicate"), ("D2a", "D2a", "duplicate"), ("D2b", "D2b_lost", "lost")):
        w = (np.log(80) - np.log(40)) / (np.log(220) - np.log(40))
        pb = mp.OBS[(k, 20)] + w * (mp.OBS[(k, 200)] - mp.OBS[(k, 20)])
        ibe.append(abs(hs[d][f_][0] - pb))
    ext, tot = 0, 0
    for nm_ in ("e1", "e2", "e8"):
        d_ = pd.read_json(ROOT / "results" / f"{nm_}.jsonl", lines=True)
        d_ = d_[d_.killed & d_.settle_s.notna()]
        base_ = 0.06 + 3.0 * d_.L / 1000 + 0.05 + d_.L / 1000
        ext += int((d_.settle_s > base_ + 0.04).sum()); tot += len(d_)
    N["settle_ext"], N["settle_tot"] = f"{ext:,}", f"{tot:,}"
    N["ho_ib_err"] = f"{100 * float(np.mean(ibe)):.1f}"
    # simplest baseline: the share of a run that is not exposed, or the loss share, scales as 1/L from the observed rate at L=20
    sbe = []
    for d, k, f_ in (("D1", "D1", "duplicate"), ("D2a", "D2a", "duplicate"), ("D2b", "D2b_lost", "lost")):
        r20 = mp.OBS[(k, 20)]
        pb = (1 - (1 - r20) / 3) if f_ == "duplicate" else r20 / 3
        sbe.append(abs(hs[d][f_][0] - pb))
    N["ho_sb_err"] = f"{100 * float(np.mean(sbe)):.1f}"
    N["holdout_par"] += (f" With three points this does not show that the model beats a simple baseline, since interpolating the observed rates at $L=20$ and $L=200$ linearly in $\\log(L+20)$ gives a mean absolute error of {N['ho_ib_err']} points at $L=60$, a baseline we chose after seeing the data, and scaling the unexposed share at $L=20$ by the ratio of the latencies gives {N['ho_sb_err']} points. "
                         f"Recomputed post hoc with the mean window over the mean step, the model has a mean absolute error of {N['ho_ph_err']} points at $L=60$ and {'all three' if N['ho_ph_in']=='3' else N['ho_ph_in']+' of the three'} predictions fall inside the interval. This supports the estimator change but cannot test it, since the same kill outcomes motivated it.")
    HO = [(pr[k], hs[d][f_][0], hs[d][f_][1], hs[d][f_][2]) for d, k, f_ in (("D1", "D1", "duplicate"), ("D2a", "D2a", "duplicate"), ("D2b", "D2b_lost", "lost"))]
    mp.F["fig_window"] += "\n\\addplot+[only marks,mark=o,mark size=2.4pt,color=black,error bars/.cd,y dir=both,y explicit] coordinates {" + " ".join(f"({x:.4f},{y:.4f}) += (0,{max(hi - y, 0):.4f}) -= (0,{max(y - lo, 0):.4f})" for x, y, lo, hi in HO) + "};"
    # cost table
    t0 = timings(0)
    nkdf = jl("e6_nokill_L0")
    rec = jl("e6_recovery")
    rows = []
    for d in mp.DES:
        sb = nkdf[nkdf.design == d].state_bytes.median() / 20
        pers = [x["persist"] for r in nkdf[nkdf.design == d].timings for x in r]
        fs = rec[rec.design == d].first_send.median() * 1000
        rows.append(f"{d} & {mp.NAMES[d]} & {1000 * np.median(pers):.2f} & {1000 * np.percentile(pers, 99):.1f} & {sb:.0f} & {fs:.0f} \\\\")
        N[f"bytes_{d.lower()}"] = f"{sb:.0f}"
    dec = {d: float(np.median([x["decide"] for r in nkdf[nkdf.design == d].timings for x in r])) * 1000 for d in ("D1", "D4")}
    N["dec_d4"], N["dec_d1"] = f"{dec['D4']:.1f}", f"{dec['D1']:.2f}"
    N["rec_med"] = f"{rec.groupby('design').first_send.median().max() * 1000:.0f}"
    mp.F["table_cost"] = "\n".join(rows)
    e5 = jl("e5")
    d = e5[e5.killed & ~e5.pre_start]
    t200 = timings(200)
    step = float(np.median([c["sec"] for c in cap])) + t200["D1"]["step"]
    N["e5_window"] = f"{100 * t200['D1']['vis'] / step:.0f}"
    a = d[d.design == "D1"]
    o = d[d.design != "D1"]
    N["e5_landed"] = str(len(d))
    N["e5_d1"] = f"{int((a.outcome == 'duplicate').sum())} duplicates in {len(a)} kills, against {len(a) * t200['D1']['vis'] / step:.1f} expected,"
    N["e5_other"] = f"{int((o.outcome != 'exact').sum())} failures in {len(o)} kills"
    # assemble
    body = (PAPER / "template.tex").read_text()
    secs = {"ABSTRACT": T.ABSTRACT, "S1": T.S1, "S2": T.S2, "S3": T.S3, "S4": T.S4, "S5": T.S5, "S6": T.S6, "S7": T.S7, "S8": T.S8, "S9": T.S9, "S10": T.S10, "BIB": T.BIB}
    for k, v in secs.items():
        body = body.replace(f"%%{k}%%", v.strip())
    body = body.replace("%%NUMBERS%%", "")
    toks = {**N, **{k: v for k, v in mp.F.items() if isinstance(v, str)}}
    for k, v in toks.items():
        body = body.replace(f"@@{k}@@", str(v))
    left = re.findall(r"@@[a-zA-Z0-9_]+@@", body)
    if left:
        raise SystemExit(f"unreplaced tokens: {sorted(set(left))}")
    (PAPER / "main.tex").write_text(body)
    (PAPER / "numbers.json").write_text(json.dumps(N, indent=1))
    print("built main.tex", len(body))


if __name__ == "__main__":
    main()
