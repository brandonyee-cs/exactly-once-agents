import sqlite3, json
from pathlib import Path


def ledger_rows(db_path, run_id):
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute("SELECT step,tool,title FROM ledger WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
    sql_dups = db.execute("SELECT COUNT(*) FROM (SELECT step FROM ledger WHERE run_id=? GROUP BY step HAVING COUNT(*)>1)", (run_id,)).fetchone()[0]
    db.close()
    return rows, sql_dups


def classify(rows, sql_dups, intended, state, n_steps):
    by = {}
    for s, t, ti in rows:
        by.setdefault(s, []).append((t, ti))
    dup = sorted(s for s, v in by.items() if len(v) > 1)
    lost = sorted(s for s in range(n_steps) if s not in by)
    div, wrong = [], []
    for s, v in by.items():
        if len(v) == 1:
            if state is not None and s < len(state) and tuple(state[s]) != tuple(v[0]):
                div.append(s)
            if s < len(intended) and tuple(intended[s]) != tuple(v[0]):
                wrong.append(s)
    if len(dup) != sql_dups:
        raise RuntimeError(f"checker disagrees with independent SQL count: {len(dup)} vs {sql_dups}")
    out = {"duplicate": bool(dup), "lost": bool(lost), "divergent": bool(div), "wrong_content": bool(wrong),
           "n_dup_steps": len(dup), "n_lost_steps": len(lost), "n_rows": len(rows)}
    out["exact"] = not (dup or lost or div or wrong)
    out["outcome"] = "duplicate" if dup else "lost" if lost else "divergent" if div else "wrong_content" if wrong else "exact"
    return out
