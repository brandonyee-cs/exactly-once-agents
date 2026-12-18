import json, sys
from pathlib import Path
import numpy as np
from replay.capture import GGUF, ROOT
from llama_cpp import Llama

V = 151936


def main(n=40, tail=40):
    llm = Llama(model_path=GGUF, n_ctx=4096, n_threads=3, n_threads_batch=3, n_batch=512, seed=0, verbose=False)

    def lg():
        return np.array(llm._ctx.get_logits()[:V], dtype=np.float32).copy()

    def run(toks, split):
        llm.reset()
        llm._ctx.kv_cache_clear()
        llm.eval(toks[:split])
        for t in toks[split:]:
            llm.eval([t])
        return lg()
    out = {}
    for name, f in (("tool", "capture_llama.json"), ("open", "capture_open_llama.json")):
        recs = json.loads((ROOT / "results" / f).read_text())
        sel = [r for r in recs if 5 <= r["step"] <= 8][:n]
        rows = []
        for r in sel:
            toks = llm.tokenize(r["prompt"].encode(), add_bos=False)
            a = run(toks, len(toks))
            b = run(toks, len(toks) - tail)
            c = run(toks, 2)
            s = np.sort(a)[::-1]
            rows.append({"prefix_vs_tail1": float(np.abs(a - b).max()), "prefix_vs_all1": float(np.abs(a - c).max()), "argmax_flip_tail": int(a.argmax() != b.argmax()),
                         "argmax_flip_all": int(a.argmax() != c.argmax()), "top2_gap": float(s[0] - s[1])})
        out[name] = rows
        print(name, len(rows), "median max diff (tail decode)", np.median([x["prefix_vs_tail1"] for x in rows]), "max", max(x["prefix_vs_tail1"] for x in rows),
              "argmax flips", sum(x["argmax_flip_tail"] for x in rows), "of", len(rows), flush=True)
    (ROOT / "results" / "decode_vs_prefill.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
