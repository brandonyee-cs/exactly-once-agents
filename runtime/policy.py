import hashlib, json, re

TOOLS = ["create_ticket", "notify", "escalate", "skip"]
HEADER = ("You are a work-order triage agent. For each request output one JSON tool call.\n"
          "Tools: create_ticket, notify, escalate, skip. Title is at most 12 words.\n\n")


def build_prompt(history, request):
    """append-only prompt: header + every earlier (request, call) pair + the new request."""
    s = HEADER
    for i, (rq, tool, title) in enumerate(history):
        s += f"Request {i + 1}: {rq}\nCall {i + 1}: " + json.dumps({"tool": tool, "title": title}) + "\n"
    s += f"Request {len(history) + 1}: {request}\nCall {len(history) + 1}: "
    return s


class Scripted:
    name = "scripted"

    def decide(self, history, request):
        h = hashlib.sha256(request.encode()).digest()
        tool = TOOLS[h[0] % 4]
        words = request.split()[:6]
        return tool, " ".join(words) + f" #{h[1] % 100}"


GRAMMAR = (r'root ::= "{\"tool\": \"" ("create_ticket" | "notify" | "escalate" | "skip") "\", \"title\": \"" [a-zA-Z0-9 ,.-]{1,60} "\"}"')


def parse_call(text):
    m = re.search(r'"tool"\s*:\s*"([a-z_]+)"\s*,\s*"title"\s*:\s*"([^"]*)"', text)
    if not m or m.group(1) not in TOOLS:
        return "skip", "PARSE_FAILURE " + hashlib.sha256(text.encode()).hexdigest()[:8], True
    return m.group(1), m.group(2).strip(), False


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class LlamaCpp:
    name = "llamacpp"

    def __init__(self, gguf, n_threads=8, n_batch=512, n_ubatch=None, temp=0.0, seed=0):
        from llama_cpp import Llama, LlamaGrammar
        kw = dict(model_path=gguf, n_ctx=4096, n_threads=n_threads, n_threads_batch=n_threads, n_batch=n_batch, seed=0, verbose=False)
        if n_ubatch:
            kw["n_ubatch"] = n_ubatch
        self.llm = Llama(**kw)
        self.grammar = LlamaGrammar.from_string(GRAMMAR)
        self.last_prefill = None
        self.last_logits = None
        self.temp, self.seed = temp, seed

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
        out = self.llm.create_completion(prompt, max_tokens=48, temperature=self.temp, top_k=(1 if self.temp == 0 else 40), top_p=(1.0 if self.temp == 0 else 0.95), seed=self.seed, grammar=self.grammar,
                                         logits_processor=LogitsProcessorList([proc]))
        self.last_logits = box.get("first")
        return out["choices"][0]["text"]

    def decide(self, history, request):
        text = self.generate(build_prompt(history, request))
        tool, title, bad = parse_call(text)
        return tool, title

    def reset(self):
        self.llm.reset()


class HF:
    name = "transformers"

    def __init__(self, path, n_threads=8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(n_threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        self.cache = None
        self.cached_ids = []
        self.last_prefill = None
        self.last_logits = None
        self.last_margins = None

    def generate(self, prompt, batch_extra=()):
        import numpy as np
        torch = self.torch
        ids = self.tok(prompt, return_tensors="pt")["input_ids"]
        lst = ids[0].tolist()
        if self.cache is not None and not batch_extra:
            k = min(common_prefix(self.cached_ids, lst), len(lst) - 1)
            drop = self.cache.get_seq_length() - k
            if drop > 0:
                self.cache.crop(-drop)
            self.last_prefill = len(lst) - k
            with torch.no_grad():
                g = self.model.generate(input_ids=ids, past_key_values=self.cache, max_new_tokens=40, do_sample=False,
                                        temperature=None, top_p=None, top_k=None, pad_token_id=self.tok.eos_token_id, return_dict_in_generate=True, output_scores=True)
            seq = g.sequences[0].tolist()
            self.last_logits = g.scores[0][0].numpy().astype(np.float32).copy()
            self.last_margins = [float((lambda t: t[0] - t[1])(torch.topk(sc[0], 2).values)) for sc in g.scores]
            self.cache = g.past_key_values
            self.cached_ids = seq[:-1]
        else:
            self.last_prefill = len(lst)
            with torch.no_grad():
                g = self.model.generate(input_ids=ids, max_new_tokens=40, do_sample=False, temperature=None, top_p=None, top_k=None,
                                        pad_token_id=self.tok.eos_token_id, return_dict_in_generate=True, use_cache=True, output_scores=True)
            seq = g.sequences[0].tolist()
            self.last_logits = g.scores[0][0].numpy().astype(np.float32).copy()
            self.last_margins = [float((lambda t: t[0] - t[1])(torch.topk(sc[0], 2).values)) for sc in g.scores]
            self.cache = g.past_key_values
            self.cached_ids = seq[:-1]
        return self.tok.decode(seq[len(lst):], skip_special_tokens=True)

    def decide(self, history, request):
        text = self.generate(build_prompt(history, request))
        tool, title, bad = parse_call(text)
        return tool, title
