"""Reading model files without loading them: from the disk or piece by piece from the internet (HTTP range requests). numpy only."""
import http.client, json, math, os, re, struct, threading, time, urllib.error, urllib.parse, urllib.request
import numpy as np

SITE = "https://huggingface.co"
AGENT = {"User-Agent": "genuine-check/1.0"}
LIMIT = 1 << 30                                              # nothing in a file may make us read more than this at once


class Disk:
    def __init__(self, path):
        self.name, self.size = path, os.path.getsize(path); self.map = np.memmap(path, np.uint8, "r") if self.size else np.zeros(0, np.uint8); self.seen = 0

    def read(self, at, n):
        if at < 0 or n < 0 or at + n > self.size: raise ValueError(f"{self.name}: asks for bytes outside of the file")
        self.seen += n; return self.map[at:at + n]

    def many(self, pieces): return [self.read(a, n) for a, n in pieces]


class Web:
    """a file on a web server that answers range requests"""
    def __init__(self, url):
        self.name, self.url, self.seen, self.asked, self.lock, self.here = url, url, 0, 0, threading.Lock(), threading.local()
        self.final, self.size = self.find()

    def find(self):
        with urllib.request.urlopen(urllib.request.Request(self.url, headers={**AGENT, "Range": "bytes=0-0"}), timeout=60) as r:
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
            if r.status != 206 or not total.isdigit(): raise ValueError("the server does not answer range requests")
            return r.url, int(total)

    def read(self, at, n):
        if at < 0 or n < 0 or n > LIMIT or at + n > self.size: raise ValueError(f"{self.name}: asks for bytes outside of the file")
        if n == 0: return np.zeros(0, np.uint8)
        for attempt in range(6):
            try:
                u = urllib.parse.urlsplit(self.final); c = getattr(self.here, "c", None)
                if c is None or c.host != u.hostname: c = self.here.c = (http.client.HTTPConnection if u.scheme == "http" else http.client.HTTPSConnection)(u.hostname, u.port, timeout=60)
                c.request("GET", u.path + ("?" + u.query if u.query else ""), headers={**AGENT, "Range": f"bytes={at}-{at + n - 1}"})
                r = c.getresponse(); b = r.read()
                if r.status == 206 and len(b) == n:
                    with self.lock: self.seen += n; self.asked += 1
                    return np.frombuffer(b, np.uint8)
                self.here.c = None
                if r.status in (401, 403, 302, 400): self.final, _ = self.find()      # the address of the storage server has run out
            except (OSError, http.client.HTTPException): self.here.c = None
            time.sleep(.5 * 2 ** attempt)
        raise OSError(f"no answer from {urllib.parse.urlsplit(self.final).hostname}")

    def many(self, pieces): return [self.read(a, n) for a, n in pieces]                     # the parallel work is done one level higher, tensor by tensor


def web_json(path):
    with urllib.request.urlopen(urllib.request.Request(SITE + path, headers=AGENT), timeout=60) as r: return json.load(r)


class Place:
    """a folder, a single file or a Hugging Face repository (owner/name, owner/name@revision, owner/name/file)"""
    def __init__(self, where):
        self.where, self.only, self.open = where, None, {}
        if os.path.isdir(where): self.kind, self.root = "disk", where; self.files = [f for f in os.listdir(where) if not f.startswith(".")]
        elif os.path.isfile(where): self.kind, self.root, self.only = "disk", os.path.dirname(where) or ".", os.path.basename(where); self.files = [f for f in os.listdir(self.root) if not f.startswith(".")]
        else:
            m = re.fullmatch(r"([\w.-]+/[\w.-]+?)(?:@([\w.-]+))?(?:/(.+))?", where)
            if not m: raise SystemExit(f"no such file, folder or repository: {where}")
            self.kind, self.root, rev, self.only = "web", m[1], m[2] or "main", m[3]; self.rev = rev
            info = web_json(f"/api/models/{m[1]}/revision/{rev}")
            self.files, self.rev = [f["rfilename"] for f in info["siblings"]], info["sha"]

    def get(self, name):
        if name not in self.open:
            self.open[name] = Disk(os.path.join(self.root, name)) if self.kind == "disk" else Web(f"{SITE}/{self.root}/resolve/{self.rev}/{urllib.parse.quote(name)}")
        return self.open[name]

    def small(self, name, most=1 << 26):
        """a small text file, or None"""
        if name not in self.files: return None
        if self.kind == "disk":
            p = os.path.join(self.root, name); return open(p, "rb").read() if os.path.getsize(p) <= most else None
        with urllib.request.urlopen(urllib.request.Request(f"{SITE}/{self.root}/resolve/{self.rev}/{urllib.parse.quote(name)}", headers=AGENT), timeout=60) as r: b = r.read(most + 1)
        return b if len(b) <= most else None

    def seen(self): return sum(f.seen for f in self.open.values())


class Tensor:
    """name, shape with the length of a row last, how it is stored and where"""
    def __init__(self, name, shape, kind, file, at, size):
        self.name, self.shape, self.kind, self.file, self.at, self.size = name, tuple(shape), kind, file, at, size
        self.cols = shape[-1] if shape else 1; self.count = math.prod(shape); self.rows = self.count // max(self.cols, 1)


WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


def safetensors(place):
    """all tensors of a folder or repository with safetensors files"""
    names = [place.only] if place.only else sorted(f for f in place.files if f.endswith(".safetensors"))
    index = place.small("model.safetensors.index.json") if not place.only else None
    if index: names = sorted(set(json.loads(index)["weight_map"].values()))
    elif not place.only and "model.safetensors" in names: names = ["model.safetensors"]
    out = {}
    for n in names:
        f = place.get(n); size = struct.unpack("<Q", f.read(0, 8).tobytes())[0]
        if size > min(f.size - 8, 1 << 28): raise ValueError(f"{n}: damaged header")
        for k, v in json.loads(f.read(8, size).tobytes()).items():
            if k == "__metadata__": continue
            a, b = v["data_offsets"]; shape = [int(s) for s in v["shape"]]
            if v["dtype"] not in WIDTH or any(s < 0 for s in shape) or b - a != math.prod(shape) * WIDTH[v["dtype"]] or a < 0 or 8 + size + b > f.size: raise ValueError(f"{n}: damaged entry {k!r}")
            out[k] = Tensor(k, shape, v["dtype"], f, 8 + size + a, b - a)
    return out


class Cursor:
    """reads the head of a GGUF file from the front to the back"""
    def __init__(self, file): self.f, self.at, self.buf, self.got = file, 0, b"", 0

    def take(self, n):
        if n > self.f.size - self.at: raise ValueError("damaged GGUF head")
        while self.got < self.at + n:
            more = min(max(1 << 20, len(self.buf), self.at + n - self.got), self.f.size - self.got)
            self.buf += self.f.read(self.got, more).tobytes(); self.got += more
            if self.got > 1 << 28: raise ValueError("the GGUF head is too large")
        self.at += n; return self.buf[self.at - n:self.at]

    def num(self, code): return struct.unpack("<" + code, self.take(struct.calcsize(code)))[0]

    def text(self): return self.take(self.num("Q")).decode("utf-8", "replace")


CODES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf(file):
    """settings and tensors of a GGUF file"""
    from formats import BY_NUMBER, GGUF
    c = Cursor(file)
    if c.take(4) != b"GGUF": raise ValueError("not a GGUF file")
    c.num("I"); n_tensors, n_keys = c.num("Q"), c.num("Q")
    if n_tensors > 1 << 20 or n_keys > 1 << 16: raise ValueError("damaged GGUF head")

    def read(t, deep=0):
        if t == 8: return c.text()
        if t in CODES: return c.num(CODES[t])
        if t != 9 or deep > 2: raise ValueError("unknown type in the GGUF head")
        t, n = c.num("I"), c.num("Q")
        if n > 1 << 24: raise ValueError("damaged GGUF head")
        if t in CODES: return list(struct.unpack(f"<{n}{CODES[t]}", c.take(n * struct.calcsize(CODES[t]))))
        return [read(t, deep + 1) for _ in range(n)]
    keys = {}
    for _ in range(n_keys):
        k = c.text()
        if k in keys: raise ValueError(f"the key {k!r} is there twice")
        keys[k] = read(c.num("I"))
    heads = []
    for _ in range(n_tensors):
        name, nd = c.text(), c.num("I")
        if nd > 8: raise ValueError("damaged GGUF head")
        shape = [c.num("Q") for _ in range(nd)][::-1]; heads.append((name, shape, c.num("I"), c.num("Q")))
    pad = int(keys.get("general.alignment", 32)); start = (c.at + pad - 1) // pad * pad; out = {}
    for name, shape, t, at in heads:
        kind = BY_NUMBER.get(t, f"type {t}"); n = math.prod(shape)
        size = n // GGUF[kind][1] * GGUF[kind][2] if kind in GGUF else {24: n, 25: 2 * n, 26: 4 * n, 27: 8 * n, 28: 8 * n}.get(t, 0)
        if name in out: raise ValueError(f"the tensor {name!r} is there twice")
        if start + at + size > file.size: raise ValueError(f"{name}: lies outside of the file")
        out[name] = Tensor(name, shape, kind, file, start + at, size)
    return keys, out
