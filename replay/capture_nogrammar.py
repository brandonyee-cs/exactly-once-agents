"""Run B capture: same as replay/capture.py (tool task) but the policy is LlamaCppFree (no grammar)."""
import replay.capture as c
from runtime.policy_nogrammar import LlamaCppFree
c.LlamaCpp = LlamaCppFree

if __name__ == "__main__":
    c.main()
