import argparse, json, time
from pathlib import Path
import numpy as np
import os
from runtime.policy import LlamaCpp, HF, build_prompt, parse_call
OPEN = os.environ.get("AGENT_TASK") == "open"
if OPEN:
    from runtime.policy_open import OpenLlama, build_prompt, parse_call

ROOT = Path(__file__).resolve().parents[1]
GGUF = (ROOT / "data" / "gguf_path.txt").read_text().strip()
HF_PATH = str(next((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots").glob("7ae557604adf67be50417f59c2c2f167def9a775")))
SLICE0, STEPS = 2000, 9


def make_policy(backend, threads, n_batch=512, n_ubatch=None, temp=0.0, seed=0):
    if backend == "llamacpp":
        pol = (OpenLlama if OPEN else LlamaCpp)(GGUF, threads, n_batch, n_ubatch, temp, seed)
        if OPEN:
            pol.reprefill = os.environ.get("AGENT_REPREFILL") == "1"
        return pol
    return HF(HF_PATH, threads)


def slice_requests(j):
    pool = json.loads((ROOT / "data" / "requests.json").read_text())
    return pool[SLICE0 + j * STEPS: SLICE0 + (j + 1) * STEPS]


def run_slice(pol, reqs, steps=STEPS):
    hist, out = [], []
    for s in range(steps):
        prompt = build_prompt(hist, reqs[s])
        t = time.time()
        text = pol.generate(prompt)
        tool, title, bad = parse_call(text)
        out.append({"step": s, "prompt": prompt, "text": text, "tool": tool, "title": title, "bad": bad, "prefill": pol.last_prefill,
                    "sec": time.time() - t, "logits": pol.last_logits})
        hist.append((reqs[s], tool, title))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="llamacpp")
    ap.add_argument("--slices", type=int, default=38)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gguf")
    a = ap.parse_args()
    if a.gguf:
        globals()["GGUF"] = a.gguf
    pol = make_policy(a.backend, a.threads, 512, None, a.temp, a.seed)
    recs, logits = [], []
    for j in range(a.slices):
        reqs = slice_requests(j)
        if a.backend == "llamacpp":
            pol.llm.reset()
        out = run_slice(pol, reqs)
        for o in out:
            logits.append(o.pop("logits"))
            o["slice"], o["requests"] = j, reqs
            recs.append(o)
        print("slice", j, [round(o["sec"], 2) for o in out], [o["prefill"] for o in out], flush=True)
    Path(a.out).write_text(json.dumps(recs))
    np.save(a.out + ".logits.npy", np.stack(logits))


if __name__ == "__main__":
    main()
