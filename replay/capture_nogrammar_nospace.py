"""Run B2 capture (diagnostic extra): no grammar AND the prompt ends 'Call N:' without the trailing space, so the generated call tokens can match the re-tokenized prompt."""
import replay.capture as c
from runtime.policy import build_prompt as _bp
from runtime.policy_nogrammar import LlamaCppFree
c.LlamaCpp = LlamaCppFree
c.build_prompt = lambda h, r: _bp(h, r).rstrip(" ")

if __name__ == "__main__":
    c.main()
