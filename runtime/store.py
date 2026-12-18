import json, os, time
from pathlib import Path


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(path, obj):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(obj))
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, p)
    tv = time.time()
    fsync_dir(p.parent)
    return tv


def read_json(path):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.f = open(self.path, "a")
        fsync_dir(self.path.parent)

    def append(self, rec):
        self.f.write(json.dumps(rec) + "\n")
        self.f.flush()
        tv = time.time()
        os.fsync(self.f.fileno())
        return tv

    @staticmethod
    def read(path):
        p = Path(path)
        if not p.exists():
            return []
        out = []
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                break
        return out
