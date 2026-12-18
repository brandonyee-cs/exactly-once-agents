import argparse, json, math, os, random, signal, sqlite3, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def open_db(path):
    db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS ledger(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, step INTEGER, tool TEXT, title TEXT, key TEXT UNIQUE, ts REAL)")
    return db


def serve(port, db_path, median_ms):
    db = open_db(db_path)
    lock = threading.Lock()
    rng = random.Random(port)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            key = req.get("key")
            kill_pid = self.headers.get("X-Kill-Client-After-Commit")
            lat = rng.lognormvariate(math.log(median_ms), 0.3) / 1000.0 if median_ms > 0 else 0.0
            time.sleep(lat / 2)
            with lock:
                row = db.execute("SELECT id FROM ledger WHERE key=?", (key,)).fetchone() if key else None
                if row is None:
                    cur = db.execute("INSERT INTO ledger(run_id,step,tool,title,key,ts) VALUES(?,?,?,?,?,?)",
                                     (req["run_id"], req["step"], req["tool"], req["title"], key, time.time()))
                    rid, dup = cur.lastrowid, False
                else:
                    rid, dup = row[0], True
            if kill_pid and not dup:
                os.kill(int(kill_pid), signal.SIGKILL)
            time.sleep(lat / 2)
            body = json.dumps({"id": rid, "deduplicated": dup}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    srv.handle_error = lambda *a, **k: None
    print("READY", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--median-ms", type=float, default=0.0)
    a = ap.parse_args()
    serve(a.port, a.db, a.median_ms)
