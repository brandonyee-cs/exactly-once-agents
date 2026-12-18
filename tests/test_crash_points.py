import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inject.killer import run_pool, make_requests

DESIGNS = ["D0", "D1", "D2a", "D2b", "D3h", "D3s", "D4"]
POINTS = ["after_decide", "after_intent_fsync", "after_send", "svc_after_commit", "after_effect_ack", "after_checkpoint"]
# expected outcome per (design, point); None means a race, either value is accepted
EXPECT = {
    "after_decide": dict(D0="duplicate", D1="exact", D2a="exact", D2b="exact", D3h="exact", D3s="exact", D4="exact"),
    "after_intent_fsync": dict(D0="duplicate", D1="exact", D2a="exact", D2b="lost", D3h="exact", D3s="exact", D4="exact"),
    "after_send": dict(D0="duplicate", D1=None, D2a=None, D2b=None, D3h="exact", D3s="exact", D4="exact"),
    "svc_after_commit": dict(D0="duplicate", D1="duplicate", D2a="duplicate", D2b="exact", D3h="exact", D3s="exact", D4="exact"),
    "after_effect_ack": dict(D0="duplicate", D1="duplicate", D2a="duplicate", D2b="exact", D3h="exact", D3s="exact", D4="exact"),
    "after_checkpoint": dict(D0="duplicate", D1="exact", D2a="exact", D2b="exact", D3h="exact", D3s="exact", D4="exact"),
}


def main():
    root = tempfile.mkdtemp(prefix="eo_test_")
    H, step = 8, 4
    req = make_requests(root, 1, H)
    specs = []
    for d in DESIGNS:
        for pt in POINTS:
            specs.append(dict(design=d, mode="point", crash_at=f"{pt}:{step}", run_id=f"t_{d}_{pt}", steps=H, requests=req, L=20, seed=1, point=pt))
    out = Path(root) / "t.jsonl"
    run_pool(specs, 20, 8, root, out)
    res = {}
    for l in out.read_text().splitlines():
        r = json.loads(l)
        res[(r["design"], r["crash_at"].split(":")[0])] = r
    bad = 0
    print("design " + " ".join(p[:14].ljust(14) for p in POINTS))
    for d in DESIGNS:
        row = []
        for pt in POINTS:
            r = res[(d, pt)]
            e = EXPECT[pt][d]
            ok = e is None or r["outcome"] == e
            bad += (not ok)
            row.append((r["outcome"] + ("" if ok else "!!")).ljust(14))
        print(d.ljust(6), " ".join(row))
    for r in res.values():
        assert r["killed"], f"crash point did not fire: {r['run_id']}"
    nk = [dict(design=d, mode="none", run_id=f"nk_{d}", steps=H, requests=req, L=20, seed=1) for d in DESIGNS]
    out2 = Path(root) / "nk.jsonl"
    run_pool(nk, 20, 7, root, out2)
    for l in out2.read_text().splitlines():
        r = json.loads(l)
        assert r["outcome"] == "exact", f"no-kill run not exact: {r}"
    print("no-kill controls exact for all designs")
    assert bad == 0, f"{bad} outcomes differ from the expected table"
    print("PASS")


if __name__ == "__main__":
    main()
