"""CPU-only GQA balanced subset. Fetch selected ZIP members over HTTP Range."""
import collections
import concurrent.futures
import hashlib
import io
import json
import random
import sys
import threading
import time
import zipfile
from pathlib import Path

import requests


BASE = "https://downloads.cs.stanford.edu/nlp/data/gqa/"
LOCAL = threading.local()


def fetch(url, start, end):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(6):
        try:
            with LOCAL.session.get(url, headers={"Range": f"bytes={start}-{end}",
                                   "Accept-Encoding": "identity"}, stream=True, timeout=(12, 60)) as r:
                if r.status_code == 200:
                    raise ValueError("Range ignored, refusing full archive")
                r.raise_for_status()
                limits, size = r.headers["Content-Range"].split("/")
                if limits != f"bytes {start}-{end}" or len(r.content) != end-start+1:
                    raise IOError("incorrect range")
                return r.content, int(size)
        except (requests.RequestException, IOError, KeyError) as exc:
            if attempt == 5:
                raise
            print("retry", start, str(exc)[:90])
            time.sleep(2**attempt)


class Remote(io.RawIOBase):
    def __init__(self, name):
        self.url = BASE + name
        self.size = fetch(self.url, 0, 0)[1]
        self.pos = 0
        self.offset = 0
        self.buf = b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = [0, self.pos, self.size][whence] + offset
        if pos < 0:
            raise OSError("negative seek")
        self.pos = pos
        return pos

    def read(self, n=-1):
        start = self.pos
        end = min(self.size, start+n) if n >= 0 else self.size
        if start >= end:
            return b""
        if not self.offset <= start < end <= self.offset+len(self.buf):
            self.offset = start
            self.buf = b"".join(fetch(self.url, i, min(i+4194304, end)-1)[0]
                                for i in range(start, end, 4194304))
        self.pos = end
        return self.buf[start-self.offset:end-self.offset]


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf8")
    tmp.replace(path)


def select(rows, count):
    groups = collections.defaultdict(list)
    for q, r in rows.items():
        groups[str(r["imageId"])].append(q)
    ids = sorted(groups)
    rng = random.Random(42)
    rng.shuffle(ids)
    chosen = {}
    for i in ids:
        keys = sorted(groups[i])
        rng.shuffle(keys)
        for k in keys[:count-len(chosen)]:
            chosen[k] = rows[k]
        if len(chosen) == count:
            return chosen
    raise ValueError("too few questions")


def subset(root, name, splits, key, ids=None):
    archive = None
    for split, count in splits:
        path = root / f"{split}_{key}.json"
        if not path.exists():
            if archive is None:
                archive = zipfile.ZipFile(Remote(name))
            member = f"{split}_{key}.json"
            info = archive.getinfo(member)
            print("fetch", member, info.compress_size)
            rows = json.loads(archive.read(info))
            if ids is None:
                data = select(rows, count)
            else:
                data = {k: rows[k] for k in ids[split]}
            write(path, data)
            del rows
        print("ready", path)


def unpack(info, url):
    import zlib
    start = info.header_offset
    # Read the local header plus compressed bytes, allowing ZIP64 and timestamp extras.
    size = info.compress_size
    data, total = fetch(url, start, start+size+255)
    assert data[:4] == b"PK\x03\x04"
    offset = 30 + int.from_bytes(data[26:28],"little") + int.from_bytes(data[28:30],"little")
    if offset > 256:
        data, _ = fetch(url, start+offset, start+offset+size-1)
        offset = 0
    raw = data[offset:offset+size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    assert len(raw) == info.file_size and zlib.crc32(raw) == info.CRC
    return raw


def prepare(root):
    from PIL import Image
    import zlib
    root.mkdir(exist_ok=True, parents=True)
    imgs = root / "images"
    imgs.mkdir(exist_ok=True)
    splits = (("train", 10000), ("val", 5000))
    subset(root, "questions1.2.zip", splits, "balanced_questions")
    ids, meta = {}, {}
    for split, count in splits:
        data = json.loads((root / f"{split}_balanced_questions.json").read_text(encoding="utf8"))
        assert len(data) == count and all(r["question"] and r["answer"] for r in data.values())
        freq = collections.Counter(str(r["imageId"]) for r in data.values())
        ids[split] = set(freq)
        meta[split] = dict(questions=count, images=len(freq), multi=sum(v>1 for v in freq.values()),
                           types=dict(collections.Counter(r["types"]["structural"] for r in data.values())))
    assert not ids["train"] & ids["val"]
    print(meta)
    write(root / "sample.json", meta)
    source = Remote("images.zip")
    files = {Path(i.filename).stem:i for i in zipfile.ZipFile(source).infolist()
             if i.filename.lower().endswith(".jpg") and not i.filename.startswith("__")}
    keys = sorted(ids["train"] | ids["val"])
    print("images", len(keys), "bytes", sum(files[k].file_size for k in keys))

    def one(k):
        assert k.isalnum()
        p = imgs / (k+".jpg")
        info = files[k]
        raw = p.read_bytes() if p.exists() else unpack(info, source.url)
        assert zlib.crc32(raw) == info.CRC
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            width, height = im.size
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(p)
        return dict(sha256=hashlib.sha256(raw).hexdigest(), width=width, height=height, size=len(raw))

    manifest = {}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for k, value in zip(keys, pool.map(one, keys)):
            manifest[k] = value
            if len(manifest) % 50 == 0:
                print("verified", len(manifest), len(keys))
    write(root / "images.json", manifest)
    hashes = [{manifest[k]["sha256"] for k in ids[s]} for s, _ in splits]
    assert not hashes[0] & hashes[1], "cross-split duplicate image"
    subset(root, "sceneGraphs.zip", splits, "sceneGraphs", ids)
    write(root / "ready.json", dict(seed=42, splits=meta, shared_hashes=0, source=BASE))
    print("READY", root)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
