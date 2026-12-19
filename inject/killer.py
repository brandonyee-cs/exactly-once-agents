import json, os, random, signal, socket, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runtime.check import ledger_rows, classify
from runtime.policy import Scripted

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Service:
    def __init__(self, workdir, median_ms):
        self.port = free_port()
        self.db = str(Path(workdir) / f"ledger_{self.port}.db")
        self.p = subprocess.Popen([PY, "-m", "svc.ledger_service", "--port", str(self.port), "--db", self.db, "--median-ms", str(median_ms)],
                                  cwd=ROOT, stdout=subprocess.PIPE, text=True, start_new_session=True)
        if self.p.stdout.readline().strip() != "READY":
            raise RuntimeError("ledger service failed to start")

    def stop(self):
        os.killpg(self.p.pid, signal.SIGKILL)
        self.p.wait()


def launch(args, env_extra=None):
    env = dict(os.environ, PYTHONHASHSEED="0", **(env_extra or {}))
    p = subprocess.Popen([PY, "-m", "runtime.agent"] + args, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p


def wait_ready(p, timeout=120):
    t = time.time()
    line = p.stdout.readline().strip()
    if line != "READY":
        err = p.stderr.read()
        raise RuntimeError(f"runtime did not start: rc={p.poll()} out={line!r} err={err[-400:]}")
    return time.time()


def base_args(spec, svc, wd, restart=False):
    pol = spec.get("policy_restart") if (restart and spec.get("policy_restart")) else spec.get("policy", "scripted")
    a = ["--design", spec["design"], "--policy", pol, "--workdir", str(wd), "--run-id", spec["run_id"],
         "--steps", str(spec["steps"]), "--port", str(svc.port), "--requests", spec["requests"]]
    for k in ("recorded", "recorded_upto", "backend", "threads", "n_batch", "gguf", "hf_path", "temp", "seed_policy"):
        v = spec.get("recorded_upto_restart") if (restart and k == "recorded_upto" and spec.get("recorded_upto_restart") is not None) else spec.get(k)
        if v is not None:
            a += ["--" + ("seed" if k == "seed_policy" else k.replace("_", "-")), str(v)]
    return a


def intended_for(spec):
    reqs = json.loads(Path(spec["requests"]).read_text())[:spec["steps"]]
    if spec.get("intended") is not None:
        return spec["intended"]
    return [Scripted().decide([], r) for r in reqs]


def run_trial(spec, svc, root_dir):
    wd = Path(root_dir) / spec["run_id"].replace("/", "_")
    wd.mkdir(parents=True, exist_ok=True)
    args = base_args(spec, svc, wd)
    rec = {"run_id": spec["run_id"], "design": spec["design"], "policy": spec.get("policy", "scripted"), "L": spec.get("L"), "seed": spec.get("seed"),
           "mode": spec["mode"], "crash_at": spec.get("crash_at")}
    rec.update({k: spec[k] for k in ("idx", "slice", "step", "point") if k in spec})
    env = {"CRASH_AT": spec["crash_at"]} if spec["mode"] == "point" else {}
    p = launch(args, env)
    t_ready = wait_ready(p)
    killed = False
    if spec["mode"] == "uniform":
        time.sleep(spec["offset"])
        if p.poll() is None:
            p.send_signal(signal.SIGKILL)
            killed = True
        p.wait(timeout=120)
        killed = killed and p.returncode == -signal.SIGKILL
    elif spec["mode"] == "point":
        p.wait(timeout=300)
        killed = p.returncode == -signal.SIGKILL
    else:
        p.wait(timeout=300)
    rec["killed"] = killed
    rec["first_rc"] = p.returncode
    if spec["mode"] == "none" and p.returncode != 0:
        raise RuntimeError("no-kill run failed: " + p.stderr.read()[-300:])
    rows_k, _ = ledger_rows(svc.db, spec["run_id"])
    persisted = [f.name for f in wd.iterdir() if f.name in ("snapshot.json", "wal.log", "journal.log")]
    rec["rows_at_kill"] = len(rows_k)
    rec["pre_start"] = killed and len(rows_k) == 0 and not any((wd / f).stat().st_size > 0 for f in persisted)
    if killed:
        t_r = time.time()
        p2 = launch(base_args(spec, svc, wd, restart=True))
        wait_ready(p2)
        p2.wait(timeout=600)
        rec["restart_s"] = time.time() - t_r
        if p2.returncode != 0:
            raise RuntimeError("restart failed: " + p2.stderr.read()[-400:])
    elif p.returncode != 0 and not killed:
        raise RuntimeError("runtime exited abnormally: " + p.stderr.read()[-400:])
    final = json.loads((wd / "final.json").read_text())
    # settle: a request sent just before the kill can still be sleeping inside the service, so wait for the ledger to stop changing
    L_ms = spec.get("L") or 0
    t_s = time.time()
    time.sleep(0.06 + 3.0 * L_ms / 1000.0)
    prev = len(ledger_rows(svc.db, spec["run_id"])[0])
    while True:
        time.sleep(0.05 + L_ms / 1000.0)
        cur = len(ledger_rows(svc.db, spec["run_id"])[0])
        if cur == prev:
            break
        prev = cur
    rec["settle_s"] = time.time() - t_s
    rows, sql_dups = ledger_rows(svc.db, spec["run_id"])
    out = classify(rows, sql_dups, intended_for(spec), final["history"], spec["steps"])
    out.update(rec)
    out["run_time"] = final["run_time"]
    out["timings"] = final.get("timings") if spec["mode"] == "none" else None
    out["first_send"] = final.get("first_send")
    out["state_bytes"] = sum((wd / f).stat().st_size for f in ("snapshot.json", "wal.log", "journal.log") if (wd / f).exists())
    return out


def run_pool(specs, L, workers, root_dir, out_path, progress=True):
    """run specs (all with latency L) over `workers` service slots; append JSONL, resume-safe."""
    done = set()
    out_path = Path(out_path)
    if out_path.exists():
        done = {json.loads(l)["run_id"] for l in out_path.read_text().splitlines() if l.strip()}
    todo = [s for s in specs if s["run_id"] not in done]
    svcs = [Service(root_dir, L) for _ in range(workers)]
    q = list(range(len(todo)))
    lock = threading.Lock()
    f = open(out_path, "a")

    def worker(i):
        svc = svcs[i]
        while True:
            with lock:
                if not q:
                    return
                j = q.pop(0)
            r = run_trial(todo[j], svc, root_dir)
            with lock:
                f.write(json.dumps(r) + "\n")
                f.flush()

    try:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(worker, range(workers)))
    finally:
        for s in svcs:
            s.stop()
        f.close()


POOL = None


def make_requests(root_dir, seed, H):
    global POOL
    if POOL is None:
        POOL = json.loads((ROOT / "data" / "requests.json").read_text())
    start = (seed * 7919) % (len(POOL) - H)
    p = Path(root_dir) / f"req_{seed}_{H}.json"
    if not p.exists():
        p.write_text(json.dumps(POOL[start:start + H]))
    return str(p)
