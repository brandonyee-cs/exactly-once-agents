from runtime.policy import LlamaCpp, common_prefix


class LlamaCppFree(LlamaCpp):
    """Tool-task policy with the grammar removed. Identical to LlamaCpp.generate except the
    grammar= argument is dropped, max_tokens stays 48, and stop=["\\n"] is added so free text ends at the line."""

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
        out = self.llm.create_completion(prompt, max_tokens=48, temperature=self.temp, top_k=(1 if self.temp == 0 else 40), top_p=(1.0 if self.temp == 0 else 0.95),
                                         seed=self.seed, stop=["\n"], logits_processor=LogitsProcessorList([proc]))
        self.last_logits = box.get("first")
        return out["choices"][0]["text"]
