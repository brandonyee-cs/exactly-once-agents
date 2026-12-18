from runtime.policy import LlamaCpp, HF, common_prefix

HEADER = ("You are a work-order triage agent. For each request write a one-sentence note in your own words "
          "that a technician could act on.\n\n")


def build_prompt(history, request):
    s = HEADER
    for i, (rq, tool, title) in enumerate(history):
        s += f"Request {i + 1}: {rq}\nNote {i + 1}: {title}\n"
    s += f"Request {len(history) + 1}: {request}\nNote {len(history) + 1}:"
    return s


def parse_call(text):
    return "note", text.split("\n")[0].strip(), False


class OpenLlama(LlamaCpp):
    reprefill = False

    def decide(self, history, request):
        text = self.generate(build_prompt(history, request))
        tool, title, _ = parse_call(text)
        return tool, title

    def generate(self, prompt):
        import numpy as np
        from llama_cpp import LogitsProcessorList
        toks = self.llm.tokenize(prompt.encode(), add_bos=False)
        cached = list(self.llm._input_ids[:self.llm.n_tokens])
        self.last_prefill = len(toks) - min(common_prefix(cached, toks), len(toks) - 1)
        box = {}

        def proc(ids, scores):
            if "first" not in box:
                box["first"] = np.array(scores, dtype=np.float32).copy()
            return scores
        out = self.llm.create_completion(prompt, max_tokens=40, temperature=self.temp, top_k=(1 if self.temp == 0 else 40),
                                         top_p=(1.0 if self.temp == 0 else 0.95), seed=self.seed, stop=["\n"],
                                         logits_processor=LogitsProcessorList([proc]))
        self.last_logits = box.get("first")
        if self.reprefill:
            self.llm.n_tokens = len(toks)
            self.llm._ctx.kv_cache_seq_rm(-1, len(toks), -1)
        return out["choices"][0]["text"]


class OpenHF(HF):
    pass
