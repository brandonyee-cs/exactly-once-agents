import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import replay.capture as _cap
from runtime.policy_nogrammar import LlamaCppFree
_cap.LlamaCpp = LlamaCppFree
from replay.capture import make_policy, slice_requests, run_slice, ROOT, HF_PATH
from replay.capture import build_prompt, parse_call


def compare(ref, ref_logits, text, logits, tool, title, margins=None):
    r = {"tool_call_differs": (tool, title) != (ref["tool"], ref["title"]), "text_differs": text != ref["text"],
         "logits_bitwise_equal": bool(np.array_equal(ref_logits, logits)),
         "max_abs_logit_diff": float(np.max(np.abs(ref_logits - logits)))}
    r["min_margin"] = min(margins) if margins else None
    r["n_tokens"] = len(margins) if margins else None
    r["margins_lt_1e-4"] = int(sum(m < 1e-4 for m in margins)) if margins else None
    r["margins_lt_1e-3"] = int(sum(m < 1e-3 for m in margins)) if margins else None
    n = min(len(text), len(ref["text"]))
    d = next((i for i in range(n) if text[i] != ref["text"][i]), None)
    r["first_diff_char"] = d if d is not None else (n if len(text) != len(ref["text"]) else None)
    return r


def regen_cold(pol, backend, rec):
    if backend == "llamacpp":
        pol.llm.reset()
    else:
        pol.cache, pol.cached_ids = None, []
    text = pol.generate(rec["prompt"])
    tool, title, _ = parse_call(text)
    return text, pol.last_logits, tool, title


def hf_batched(pol, recs, idx, others):
    import torch
    tok = pol.tok
    tok.padding_side = "left"
    prompts = [recs[idx]["prompt"]] + [recs[o]["prompt"] for o in others]
    enc = tok(prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        g = pol.model.generate(**enc, max_new_tokens=40, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id,
                               return_dict_in_generate=True, output_scores=True)
    text = tok.decode(g.sequences[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tool, title, _ = parse_call(text)
    return text, g.scores[0][0].numpy().astype(np.float32), tool, title


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--ubatch", type=int)
    ap.add_argument("--single", type=int)
    ap.add_argument("--gguf")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--batched", action="store_true")
    ap.add_argument("--rebuild-slices", type=int, default=0)
    a = ap.parse_args()
    if a.gguf:
        import replay.capture as _c
        _c.GGUF = a.gguf
    recs = json.loads(Path(a.capture).read_text())
    L = np.load(a.capture + ".logits.npy")
    sel = [i for i, r in enumerate(recs) if 5 <= r["step"] <= 8][:a.n]
    out = []
    if a.single is not None:
        pol = make_policy(a.backend, a.threads, a.n_batch, a.ubatch)
        text, lg, tool, title = regen_cold(pol, a.backend, recs[a.single])
        print("RESULT " + json.dumps(compare(recs[a.single], L[a.single], text, lg, tool, title)))
        return
    if a.cond in ("R0", "R5"):
        for i in sel:
            p = subprocess.run([sys.executable, "-m", "replay.regen_nogrammar", "--backend", a.backend, "--cond", a.cond, "--capture", a.capture, "--out", "-",
                                "--threads", str(a.threads), "--single", str(i)] + (["--gguf", a.gguf] if a.gguf else []), cwd=ROOT, capture_output=True, text=True, timeout=600)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                raise RuntimeError("fresh process failed: " + p.stderr[-400:])
            r = json.loads(line[0][7:])
            r.update(idx=i, slice=recs[i]["slice"], step=recs[i]["step"])
            out.append(r)
    elif a.cond in ("R4", "T3"):
        pol = make_policy(a.backend, a.threads)
        for j in range(a.rebuild_slices):
            if a.backend == "llamacpp":
                pol.llm.reset()
            res = run_slice(pol, slice_requests(j))
            for o in res:
                i = j * 9 + o["step"]
                if 5 <= o["step"] <= 8:
                    r = compare(recs[i], L[i], o["text"], o["logits"], o["tool"], o["title"])
                    r.update(idx=i, slice=j, step=o["step"])
                    out.append(r)
            print(a.cond, "slice", j, flush=True)
    else:
        pol = make_policy(a.backend, a.threads, a.n_batch, a.ubatch, a.temp, a.seed_base)
        for k, i in enumerate(sel):
            pol.seed = a.seed_base + i
            if a.batched:
                others = [sel[(k + d) % len(sel)] for d in (1, 2, 3)]
                text, lg, tool, title = hf_batched(pol, recs, i, others)
            else:
                text, lg, tool, title = regen_cold(pol, a.backend, recs[i])
            r = compare(recs[i], L[i], text, lg, tool, title, None if a.batched else getattr(pol, 'last_margins', None))
            r.update(idx=i, slice=recs[i]["slice"], step=recs[i]["step"])
            out.append(r)
            if k % 20 == 0:
                print(a.cond, k, flush=True)
    Path(a.out).write_text(json.dumps({"backend": a.backend, "cond": a.cond, "threads": a.threads, "n_batch": a.n_batch, "ubatch": a.ubatch, "rows": out}))


if __name__ == "__main__":
    main()
