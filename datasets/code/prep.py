#!/usr/bin/env python3
"""Fetch one task of the 100-task set into data/<task>/ (2026-09-29; spec in spec.py).

Output per task:
  train-00000.parquet ...  test-00000.parquet ...   columns: image (bytes), label (int32)
  meta.json   source, splits used, counts per split, class names (when known), processing
  (medmnist: the official <name>_224.npz is stored as is, plus meta.json)
Streams from the Hub (no local copy of the original download). FusionBench tasks keep the original image
bytes; the others are re-encoded as JPEG (quality 95) only when the short side exceeds 256, shrunk to 256.
A task is skipped when its meta.json exists (delete it to redo). Usage: prep.py <task> [<task> ...]
"""
import hashlib
import io
import json
import sys
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFile

Image.MAX_IMAGE_PIXELS = None          # deepfake_vs_real has a 205 MP image (not an attack)
ImageFile.LOAD_TRUNCATED_IMAGES = True # yoga_poses has one truncated JPEG

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spec import S  # noqa: E402

# Hub revisions the reference splits were built from (package root revisions.json); None = latest
REV = json.loads((HERE.parent / "revisions.json").read_text()) if (HERE.parent / "revisions.json").exists() else {}

OUT = HERE.parent / "data"
SHARD_ROWS = 20_000
SCHEMA = pa.schema([("image", pa.binary()), ("label", pa.int32())])
MEDMNIST = "https://zenodo.org/records/10519652/files/{}_224.npz?download=1"
CASSAVA = "https://storage.googleapis.com/emcassavadata/cassavaleafdata.zip"
IMG_EXT = ("jpg", "jpeg", "png", "webp", "image", "img")


class Writer:
    def __init__(self, d, split):
        self.d, self.split, self.buf, self.n, self.part, self.w = d, split, [], 0, 0, None

    def add(self, img, label):
        self.buf.append((img, label))
        self.n += 1
        if len(self.buf) >= 1000:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        if self.w is None:
            self.w = pq.ParquetWriter(self.d / f"{self.split}-{self.part:05d}.parquet.tmp", SCHEMA)
        self.w.write_table(pa.table({"image": [b for b, _ in self.buf], "label": [int(l) for _, l in self.buf]}, schema=SCHEMA))
        self.buf = []
        if self.n >= (self.part + 1) * SHARD_ROWS:
            self.close_part()

    def close_part(self):
        if self.w is not None:
            self.w.close()
            tmp = self.d / f"{self.split}-{self.part:05d}.parquet.tmp"
            tmp.rename(tmp.with_suffix(""))
            self.w = None
            self.part += 1

    def close(self):
        self.flush()
        self.close_part()



NET_RETRIES = 5   # network errors are retried after 60, 120, ... s, then the task fails


def network_error(e):
    """True for errors from fetching a file (rate limit, server error, connection, timeout), which must not be recorded
    as an unreadable image: such rows would silently go missing and the shipped split indices would no longer match."""
    names = {c.__name__ for c in type(e).__mro__}
    if names & {"HTTPError", "HfHubHTTPError", "ConnectionError", "Timeout", "ReadTimeout", "RequestException",
                "TimeoutError", "ConnectionResetError", "IncompleteRead", "LocalEntryNotFoundError"}:
        return True
    m = str(e)
    return any(k in m for k in ("429", "Too Many Requests", "rate limit", "502 ", "503 ", "504 ", "Connection reset"))

def shrink(raw, keep):
    if keep:
        return raw
    im = Image.open(io.BytesIO(raw))
    w, h = im.size
    if min(w, h) <= 256:
        return raw
    s = 256 / min(w, h)
    im = im.convert("RGB").resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=95)
    return b.getvalue()


def image_bytes(v):
    if isinstance(v, dict):
        if v.get("bytes"):
            return v["bytes"]
        p = v.get("path")
        if p and p.startswith("hf:"):
            from huggingface_hub import HfFileSystem
            with HfFileSystem().open(p.split(":", 1)[1].lstrip("/"), "rb") as f:
                return f.read()
        if p and Path(p).exists():
            return Path(p).read_bytes()
        if p:
            raise FileNotFoundError(p)
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if isinstance(v, Image.Image):
        b = io.BytesIO()
        v.save(b, "PNG")
        return b.getvalue()
    raise TypeError(type(v))


def in_test(key, label):
    return int(hashlib.sha256(f"{label}|{key}".encode()).hexdigest()[:8], 16) % 100 < 20


def hf_task(task, sp, d):
    import datasets
    from datasets import Image as HFImage

    cfg = sp.get("config")
    splits = {"train": sp.get("train", "train")}
    if not sp.get("self"):
        splits["test"] = sp.get("test", "test")
    meta = {"task": task, "source": sp["hf"], "config": cfg, "split_map": splits, "self_split": bool(sp.get("self")),
            "keep_original_bytes": bool(sp.get("keep")), "cap_train": sp.get("cap"), "counts": {}}
    str_labels, names = {}, None
    writers = {"train": Writer(d, "train"), "test": Writer(d, "test")}
    for out_split, hf_split in splits.items():
        if sp.get("wds_files"):
            ds = datasets.load_dataset("webdataset", data_files={hf_split: f"hf://datasets/{sp['hf']}" + (f"@{REV[sp['hf']]}" if sp['hf'] in REV else "") + f"/{hf_split}/*.tar"},
                                       split=hf_split, streaming=True)
        else:
            ds = datasets.load_dataset(sp["hf"], cfg, split=hf_split, streaming=True, revision=REV.get(sp["hf"]))
        feats = ds.features or {}
        img_col = next((k for k, v in feats.items() if isinstance(v, HFImage)), None)
        if img_col is None:
            img_col = next((k for k in feats if k.lower() in IMG_EXT), None)
        if img_col is not None and isinstance(feats.get(img_col), HFImage) and not sp.get("decode"):
            ds = ds.cast_column(img_col, HFImage(decode=False))
        lab = sp.get("label") or next((k for k in ("label", "labels", "cls") if k in feats), None)
        if names is None and isinstance(lab, str) and hasattr(feats.get(lab), "names"):
            names = list(feats[lab].names)
        if sp.get("cap") and out_split == "train":
            ds = ds.shuffle(seed=0, buffer_size=5_000)   # 20k full-size Wake-Vision images OOM'd a 32G job
        n = 0
        for i, ex in enumerate(ds):
            col = img_col or next(k for k in ex if k.lower() in IMG_EXT)
            if isinstance(lab, tuple):
                y = ex[lab[0]] * 10 + ex[lab[1]]          # combined label, remapped to 0..K-1 after the pass
                y = str_labels.setdefault(("combo", y), len(str_labels))
            else:
                y = ex[lab]
                if isinstance(y, (bool, np.bool_)):
                    y = int(y)
                if isinstance(y, str):
                    y = int(y) if y.strip().isdigit() else str_labels.setdefault(y, len(str_labels))
            raw = None
            for attempt in range(NET_RETRIES + 1):
                try:
                    raw = shrink(image_bytes(ex[col]), sp.get("keep"))
                    break
                except (OSError, ValueError) as e:    # unreadable file in the repo (e.g. waste_sorting); FileNotFoundError is re-raised
                    if isinstance(e, FileNotFoundError):
                        raise
                    if network_error(e):                 # HTTP 429/5xx, connection or timeout: retry, never record as a bad image
                        if attempt < NET_RETRIES:
                            wait = 60 * (attempt + 1)
                            print(f"[prep] {task} {hf_split}:{i} network error ({type(e).__name__}: {e}); retry in {wait}s", flush=True)
                            time.sleep(wait)
                            continue
                        raise RuntimeError(f"{task} {hf_split}:{i}: network error while streaming ({type(e).__name__}: {e}). "
                                           "Set HF_TOKEN or run fewer tasks in parallel, then rerun this task.") from e
                    meta.setdefault("skipped_unreadable", []).append(f"{hf_split}:{i}")
                    print(f"[prep] {task} {hf_split}:{i} skipped as unreadable: {type(e).__name__}: {e}", flush=True)
                    break
            if raw is None:
                continue
            target = out_split
            if sp.get("self"):
                target = "test" if in_test(ex.get("__key__", i), y) else "train"
            writers[target].add(raw, y)
            n += 1
            if sp.get("cap") and out_split == "train" and n >= sp["cap"]:
                break
            if n % 20000 == 0:
                print(f"  {task} {hf_split}: {n}", flush=True)
    for w in writers.values():
        w.close()
    meta["counts"] = {k: w.n for k, w in writers.items()}
    if isinstance(sp.get("label"), tuple) and str_labels:   # combined label: name each class "<a> <b>"
        fa, fb = (getattr(feats.get(c), "names", None) for c in sp["label"])
        if fa and fb:
            names = [None] * len(str_labels)
            for (_, code), idx in str_labels.items():
                names[idx] = f"{fa[code // 10]} {fb[code % 10]}"
    if str_labels:
        meta["label_strings"] = {str(k): v for k, v in str_labels.items()}
    meta["class_names"] = names
    if sp["hf"].startswith("clip-benchmark/wds_"):
        for f in ("classnames.txt", "zeroshot_classification_templates.txt"):
            try:
                url = f"https://huggingface.co/datasets/{sp['hf']}/resolve/{REV.get(sp['hf'], 'main')}/{f}"
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ratw-datasets/0.1"}), timeout=60) as r:
                    (d / f).write_bytes(r.read())
            except Exception as e:  # noqa
                meta.setdefault("missing_files", []).append(f"{f}: {e}")
        cn = d / "classnames.txt"
        if cn.exists():
            meta["class_names"] = [x for x in cn.read_text().splitlines() if x.strip()]
    return meta


def archive(task, sp, d):
    """sp['files'] = {out_split: [repo paths]}; the class is the image's parent folder name."""
    import tarfile
    from huggingface_hub import hf_hub_download
    tmp = HERE.parent / "tmp" / task
    tmp.mkdir(parents=True, exist_ok=True)
    per_split = {}
    if sp.get("split_dirs"):                     # one archive holding train/ valid/ test/ folders
        (rp,) = sp["files"]["all"]
        local = hf_hub_download(sp["hf"], rp, repo_type="dataset", local_dir=tmp, revision=REV.get(sp["hf"]))
        with zipfile.ZipFile(local) as zf:
            for n in zf.namelist():
                top = n.split("/")[0]
                if top in sp["split_dirs"] and n.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                    per_split.setdefault(sp["split_dirs"][top], []).append((n, zf.read(n)))
    for out, paths in ({} if sp.get("split_dirs") else sp["files"]).items():
        items = []
        for rp in paths:
            local = hf_hub_download(sp["hf"], rp, repo_type="dataset", local_dir=tmp, revision=REV.get(sp["hf"]))
            if local.endswith(".zip"):
                with zipfile.ZipFile(local) as zf:
                    for n in zf.namelist():
                        if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")) and "/" in n and "__MACOSX" not in n:
                            items.append((n, zf.read(n)))
            else:
                with tarfile.open(local, "r:*") as tf:
                    for m in tf:
                        if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                            items.append((m.name, tf.extractfile(m).read()))
        per_split[out] = items
    strip = sp.get("strip_prefix", "")
    cls_of = lambda n: n.split("/")[-2]
    classes = sorted({cls_of(n) for items in per_split.values() for n, _ in items})
    counts = {}
    for out, items in per_split.items():
        w = Writer(d, out)
        for n, b in sorted(items):
            w.add(shrink(b, False), classes.index(cls_of(n)))
        w.close()
        counts[out] = w.n
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return {"task": task, "source": sp["hf"], "files": sp["files"], "split_map": sp.get("split_dirs") or {k: k for k in sp["files"]},
            "counts": counts, "class_names": classes, "keep_original_bytes": False}


def domainnet(tasks):
    import datasets
    from datasets import Image as HFImage
    ds0 = datasets.load_dataset("wltjr1007/DomainNet", split="train", streaming=True, revision=REV.get("wltjr1007/DomainNet"))
    dom_names = ds0.features["domain"].names
    cls_names = ds0.features["label"].names
    want = {t.split("_", 1)[1]: t for t in tasks}
    dirs = {t: OUT / t for t in want.values()}
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    writers = {(t, s): Writer(dirs[t], s) for t in want.values() for s in ("train", "test")}
    for split in ("train", "test"):
        ds = datasets.load_dataset("wltjr1007/DomainNet", split=split, streaming=True, revision=REV.get("wltjr1007/DomainNet")).cast_column("image", HFImage(decode=False))
        for i, ex in enumerate(ds):
            t = want.get(dom_names[ex["domain"]])
            if t:
                writers[(t, split)].add(shrink(image_bytes(ex["image"]), False), ex["label"])
            if i % 50000 == 0:
                print(f"  domainnet {split}: {i}", flush=True)
    for w in writers.values():
        w.close()
    for dom, t in want.items():
        meta = {"task": t, "source": "wltjr1007/DomainNet", "domain": dom, "split_map": {"train": "train", "test": "test"},
                "counts": {s: writers[(t, s)].n for s in ("train", "test")}, "class_names": cls_names, "keep_original_bytes": False}
        (dirs[t] / "meta.json").write_text(json.dumps(meta, indent=1))


def fetch(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    for a in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ratw-datasets/0.1"}), timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            tmp.rename(dest)
            return
        except Exception as e:  # noqa
            print("retry", url, e, flush=True)
            time.sleep(10 * (a + 1))
    raise RuntimeError(url)


def medmnist(task, d):
    f = d / f"{task}_224.npz"
    if not f.exists():
        fetch(MEDMNIST.format(task), f)
    z = np.load(f, mmap_mode="r")
    counts = {k.split("_")[0]: int(z[k].shape[0]) for k in z.files if k.endswith("_labels")}
    return {"task": task, "source": "MedMNIST+ (Zenodo 10519652) " + f.name, "format": "npz (train/val/test _images, _labels)",
            "split_map": {"train": "train", "test": "test"}, "counts": counts, "keep_original_bytes": True}


def cassava(task, d):
    z = d / "cassavaleafdata.zip"
    if not z.exists():
        fetch(CASSAVA, z)
    classes = ["cbb", "cbsd", "cgm", "cmd", "healthy"]
    counts = {}
    with zipfile.ZipFile(z) as zf:
        for out, split in (("train", "train"), ("test", "test")):
            w = Writer(d, out)
            for name in sorted(zf.namelist()):
                parts = name.split("/")
                if len(parts) >= 3 and parts[-3] == split and parts[-2] in classes and not name.endswith("/"):
                    w.add(shrink(zf.read(name), False), classes.index(parts[-2]))
            w.close()
            counts[out] = w.n
    z.unlink()
    return {"task": task, "source": CASSAVA, "split_map": {"train": "train", "test": "test"}, "counts": counts,
            "class_names": classes, "keep_original_bytes": False}


def folders(task, sp, d):
    """sp['split_dirs'] = {out_split: repo dir}; files <repo dir>/<class>/<image>; class = sorted folder names (added 2026-09-30).
    Plain HTTPS downloads of the resolve URLs at <= ~10 files/s (retrying on HTTP 429), cached under tmp/<task>/."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import requests
    from huggingface_hub import HfApi, hf_hub_url, get_token
    rev = REV.get(sp["hf"])
    api, tok = HfApi(), get_token()
    hdr = {"Authorization": f"Bearer {tok}"} if tok else {}
    files = {out: sorted(f.path for f in api.list_repo_tree(sp["hf"], path_in_repo=rd, recursive=True, repo_type="dataset", revision=rev)
                         if f.path.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")))
             for out, rd in sp["split_dirs"].items()}
    tmp = HERE.parent / "tmp" / task
    lock, last = threading.Lock(), [0.0]

    def get(path):
        out = tmp / path
        if out.exists():
            return
        url = hf_hub_url(sp["hf"], path, repo_type="dataset", revision=rev)
        for attempt in range(30):
            with lock:                                   # global pacing: one request start per 0.1 s
                wait = last[0] + 0.1 - time.time()
                if wait > 0:
                    time.sleep(wait)
                last[0] = time.time()
            try:
                r = requests.get(url, headers=hdr, timeout=120)
            except requests.RequestException:
                time.sleep(10); continue
            if r.status_code == 429:
                time.sleep(60); continue
            r.raise_for_status()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.with_suffix(out.suffix + ".part").write_bytes(r.content)
            out.with_suffix(out.suffix + ".part").rename(out)
            return
        raise RuntimeError(f"could not download {path}")

    allp = [p for ps in files.values() for p in ps]
    with ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(ex.map(get, allp)):
            if i % 2000 == 0:
                print(f"  {task}: {i}/{len(allp)} files", flush=True)
    classes = sorted({p.split("/")[-2] for p in allp})
    counts = {}
    for out, ps in files.items():
        w = Writer(d, out)
        for p in ps:
            w.add(shrink((tmp / p).read_bytes(), False), classes.index(p.split("/")[-2]))
        w.close()
        counts[out] = w.n
    shutil.rmtree(tmp, ignore_errors=True)
    return {"task": task, "source": sp["hf"], "split_map": sp["split_dirs"], "counts": counts, "class_names": classes,
            "keep_original_bytes": False}


def main(tasks):
    dn = [t for t in tasks if S[t].get("kind") == "domainnet" and not (OUT / t / "meta.json").exists()]
    if dn:
        domainnet(dn)
    for t in tasks:
        sp = S[t]
        d = OUT / t
        if (d / "meta.json").exists() or sp.get("kind") == "domainnet":
            continue
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.parquet*"):          # partial output of an interrupted run
            f.unlink()
        t0 = time.time()
        kind = sp.get("kind", "hf")
        run = {"hf": lambda: hf_task(t, sp, d), "medmnist": lambda: medmnist(t, d), "cassava": lambda: cassava(t, d),
               "archive": lambda: archive(t, sp, d), "folders": lambda: folders(t, sp, d)}[kind]
        try:
            meta = run()
        except FileNotFoundError as e:
            # images stored as separate repo files that the row only names relatively (e.g. waste_sorting):
            # let `datasets` resolve and decode them, then re-encode.
            if kind != "hf":
                raise
            print(f"  {t}: image not embedded ({str(e)[:80]}); retrying with decoding", flush=True)
            for f in d.glob("*.parquet*"):
                f.unlink()
            meta = hf_task(t, {**sp, "decode": True}, d)
            meta["decoded_and_reencoded"] = True
        meta["seconds"] = round(time.time() - t0)
        meta["bytes_on_disk"] = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"done {t}: {meta['counts']} {meta['bytes_on_disk'] / 1e9:.2f} GB {meta['seconds']} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
