import argparse, hashlib, http.client, json, os, signal, sys, time
T_START = time.time()
from pathlib import Path
from runtime.store import Log, read_json, write_atomic
from runtime.policy import Scripted

KEYED = {"D3h", "D3s", "D4"}


def crash(point, step):
    if os.environ.get("CRASH_AT") == f"{point}:{step}":
        os.kill(os.getpid(), signal.SIGKILL)


def make_key(design, run_id, step, tool, title):
    if design == "D3h":
        return hashlib.sha256(f"{run_id}|{tool}|{title}".encode()).hexdigest()
    if design in ("D3s", "D4"):
        return f"{run_id}/{step}"
    return None


class Recorded:
    def __init__(self, outputs, upto, inner):
        self.outputs, self.upto, self.inner = outputs, upto, inner

    def decide(self, history, request, step):
        if step < self.upto:
            t, ti = self.outputs[step]
            return t, ti
        return self.inner.decide(history, request)


def send_effect(port, body, kill_pid=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"Content-Type": "application/json"}
    if kill_pid:
        headers["X-Kill-Client-After-Commit"] = str(kill_pid)
    conn.request("POST", "/effect", json.dumps(body), headers)
    return conn


def recover(design, wd):
    if design == "D0":
        return 0, [], None
    if design in ("D1", "D3h", "D3s"):
        s = read_json(wd / "snapshot.json")
        return (s["next_step"], [tuple(x) for x in s["history"]], None) if s else (0, [], None)
    path = wd / ("wal.log" if design in ("D2a", "D2b") else "journal.log")
    recs = Log.read(path)
    intents, done = {}, set()
    for r in recs:
        if r["t"] == "intent":
            intents[r["step"]] = (r["request"], r["tool"], r["title"])
        else:
            done.add(r["step"])
    hist, step = [], 0
    while step in done:
        hist.append(intents[step])
        step += 1
    pending = intents.get(step)
    return step, hist, ((step,) + pending if pending else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--policy", default="scripted")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--recorded")
    ap.add_argument("--recorded-upto", type=int, default=0)
    ap.add_argument("--backend", default="llamacpp")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gguf")
    ap.add_argument("--hf-path")
    a = ap.parse_args()
    wd = Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    reqs = json.loads(Path(a.requests).read_text())[:a.steps]
    inner = Scripted()
    if a.policy == "llm":
        if a.backend == "llamacpp":
            if os.environ.get("AGENT_TASK") == "open":
                from runtime.policy_open import OpenLlama
                inner = OpenLlama(a.gguf, a.threads, a.n_batch, None, a.temp, a.seed)
                inner.reprefill = os.environ.get("AGENT_REPREFILL") == "1"
            else:
                from runtime.policy import LlamaCpp
                inner = LlamaCpp(a.gguf, a.threads, a.n_batch, None, a.temp, a.seed)
        else:
            from runtime.policy import HF
            inner = HF(a.hf_path, a.threads)
    pol = Recorded(json.loads(Path(a.recorded).read_text())["outputs"] if a.recorded else [], a.recorded_upto, inner)
    d = a.design
    step, hist, pending = recover(d, wd)
    log = Log(wd / ("wal.log" if d in ("D2a", "D2b") else "journal.log")) if d in ("D2a", "D2b", "D4") else None
    print("READY", flush=True)
    t_ready = time.time()
    timings = []
    first_send = None
    if pending is not None and d == "D2b":
        s, rq, tool, title = pending
        log.append({"t": "commit", "step": s, "skipped": True})
        hist.append((rq, tool, title))
        step, pending = s + 1, None
    while step < a.steps:
        rq = reqs[step]
        t0 = time.time()
        if pending is not None:
            _, rq, tool, title = pending
        else:
            tool, title = pol.decide(hist, rq, step)
        crash("after_decide", step)
        t_iv = None
        if log is not None and pending is None:
            t_iv = log.append({"t": "intent", "step": step, "request": rq, "tool": tool, "title": title})
        crash("after_intent_fsync", step)
        pending = None
        body = {"run_id": a.run_id, "step": step, "tool": tool, "title": title}
        key = make_key(d, a.run_id, step, tool, title)
        if key:
            body["key"] = key
        kill_pid = os.getpid() if os.environ.get("CRASH_AT") == f"svc_after_commit:{step}" else None
        t1 = time.time()
        if first_send is None:
            first_send = t1 - T_START
        conn = send_effect(a.port, body, kill_pid)
        t1b = time.time()
        crash("after_send", step)
        resp = conn.getresponse()
        resp.read()
        if resp.status != 200:
            raise RuntimeError(f"effect service returned {resp.status}")
        conn.close()
        t2 = time.time()
        crash("after_effect_ack", step)
        hist.append((rq, tool, title))
        tv = None
        if d in ("D1", "D3h", "D3s"):
            tv = write_atomic(wd / "snapshot.json", {"next_step": step + 1, "history": hist})
        elif d in ("D2a", "D2b"):
            tv = log.append({"t": "commit", "step": step})
        elif d == "D4":
            tv = log.append({"t": "ack", "step": step})
        t3 = time.time()
        timings.append({"step": step, "decide": t1 - t0, "send": t1b - t1, "effect": t2 - t1, "persist": t3 - t2, "vis": (tv - t1b) if tv else None, "send_gap": (t1b - t_iv) if t_iv else None})
        crash("after_checkpoint", step)
        step += 1
    write_atomic(wd / "final.json", {"history": [[h[1], h[2]] for h in hist], "timings": timings, "run_time": time.time() - t_ready,
                                     "prefill": getattr(inner, "last_prefill", None), "first_send": first_send, "t_ready": t_ready - T_START})
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
