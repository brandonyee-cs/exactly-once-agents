"""Run B3 capture (diagnostic extra): grammar ON as in the original tool task, prompt ends 'Call N:' without the trailing space. Completes the 2x2 with the original (grammar, space), B (no grammar, space) and B2 (no grammar, no space)."""
import replay.capture as c
from runtime.policy import build_prompt as _bp
c.build_prompt = lambda h, r: _bp(h, r).rstrip(" ")

if __name__ == "__main__":
    c.main()
