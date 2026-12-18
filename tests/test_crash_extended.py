"""Extended crash-point test: edge steps, content checks and row counts.

test_crash_points.py checks the outcome label at one step. This file repeats the same
expected table at the first and last step and also requires that no outcome carries wrong
content or divergence, and that an exact outcome has exactly one effect row per step.
SIGKILL does not discard data already handed to the operating system, so this test cannot
detect a missing fsync; the paper says so.
"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject.killer import run_pool, make_requests
from test_crash_points import DESIGNS, POINTS, EXPECT

H = 8
STEPS = [0, 4, H - 1]


def main():
    root = tempfile.mkdtemp(prefix="eo_ext_")
    req = make_requests(root, 1, H)
    specs = []
    for step in STEPS:
        for d in DESIGNS:
            for pt in POINTS:
                specs.append(dict(design=d, mode="point", crash_at=f"{pt}:{step}", run_id=f"x_{d}_{pt}_{step}",
                                  steps=H, requests=req, L=20, seed=1, point=pt))
    out = Path(root) / "x.jsonl"
    run_pool(specs, 20, 8, root, out)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == len(specs), f"expected {len(specs)} rows, got {len(rows)}"
    bad = []
    for r in rows:
        pt, step = r["crash_at"].split(":")
        assert r["killed"], f"crash point did not fire: {r['run_id']}"
        exp = EXPECT[pt][r["design"]]
        if r["design"] == "D0" and step == "0" and pt in ("after_decide", "after_intent_fsync"):
            exp = "exact"  # no effect has been sent yet, so a restart from step 0 repeats nothing
        if exp is not None and r["outcome"] != exp:
            bad.append(("outcome", r["run_id"], r["outcome"], exp))
        if r["wrong_content"] or r["divergent"]:
            bad.append(("content", r["run_id"], r["wrong_content"], r["divergent"]))
        if r["outcome"] == "exact" and r["n_rows"] != H:
            bad.append(("rows", r["run_id"], r["n_rows"], H))
    for b in bad:
        print("MISMATCH", b)
    print(f"{len(rows)} crash trials at steps {STEPS}; mismatches: {len(bad)}")
    assert not bad
    print("PASS")


if __name__ == "__main__":
    main()
