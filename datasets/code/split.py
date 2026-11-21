#!/usr/bin/env python3
"""Strict train / val / test indices for one task (2026-09-29), no overlap between the three.

Input: data/<task>/ as written by prep.py (parquet shards train-*, test-*, optionally val-*; MedMNIST: one npz).
Output: splits/<task>/{train,val,test}.npy with rows (shard_id, row_in_shard) + splits/<task>/report.json.

Rules
  test  = the published test split (for the 5 single-split sets, the fixed-hash 20% made by prep.py), untouched.
  val   = the published validation split when there is one (written as val-* by prep.py, or MedMNIST's val);
          otherwise a stratified 10% of train (seed 0; classes with a single train image keep it in train).
  exact duplicates (SHA-1 of the stored image bytes / pixels): removed from train and val when the image is in
          test, and from train when it is in val. Duplicates inside one split are kept (they do not leak).
  near duplicates: 64-bit dHash on a 9x8 grey thumbnail; pairs across splits with Hamming distance <= 2 are
          COUNTED in the report (not removed).
Usage: split.py <task> [<task> ...]
"""
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "splits"
VAL_FRAC, SEED, NEAR = 0.10, 0, 2


def dhash_img(im):
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hash_bytes(b):
    im = Image.open(io.BytesIO(b))
    return hashlib.sha1(b).hexdigest(), dhash_img(im)


def load_parquet_split(d, split):
    """Returns (ids [(shard, row)], labels, sha1, dhash) for the parquet shards of one split."""
    shards = sorted(d.glob(f"{split}-*.parquet"))
    ids, labels, blobs = [], [], []
    for si, f in enumerate(shards):
        t = pq.read_table(f)
        lab = t.column("label").to_pylist()
        img = t.column("image").to_pylist()
        ids += [(si, r) for r in range(len(lab))]
        labels += lab
        blobs += img
    with ProcessPoolExecutor(8) as ex:
        hs = list(ex.map(hash_bytes, blobs, chunksize=256))
    return ids, np.array(labels, dtype=np.int64), [h[0] for h in hs], np.array([h[1] for h in hs], dtype=np.uint64), [f.name for f in shards]


def load_npz_split(z, split):
    x = z[f"{split}_images"]
    y = z[f"{split}_labels"].reshape(len(x), -1)[:, 0]
    sha = [hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest() for a in x]
    dh = np.array([dhash_img(Image.fromarray(a)) for a in x], dtype=np.uint64)
    return [(0, i) for i in range(len(x))], y.astype(np.int64), sha, dh


def popcount64(a):
    a = a.copy()
    c = np.zeros(a.shape, dtype=np.int64)
    for _ in range(64):
        c += (a & np.uint64(1)).astype(np.int64)
        a >>= np.uint64(1)
    return c


def near_pairs(src, dst, sample=20_000):
    """Fraction of `src` images with a dHash within NEAR bits of some `dst` image, estimated on at most `sample`
    src images (seed 0). Two 64-bit hashes within 2 bits agree on at least 2 of 4 16-bit bands, so candidate
    lookup through any shared band is exhaustive; `dst` hashes are deduplicated first."""
    if len(src) == 0 or len(dst) == 0:
        return {"checked": 0, "near": 0, "fraction": 0.0}
    rng = np.random.default_rng(SEED)
    if len(src) > sample:
        src = src[rng.choice(len(src), size=sample, replace=False)]
    dst_u = np.unique(dst)
    bands = [{} for _ in range(4)]
    for j, h in enumerate(dst_u):
        for b in range(4):
            bands[b].setdefault((int(h) >> (16 * b)) & 0xFFFF, []).append(j)
    hits = 0
    for h in src:
        cand = set()
        for b in range(4):
            cand.update(bands[b].get((int(h) >> (16 * b)) & 0xFFFF, ()))
        if cand:
            d = popcount64(np.bitwise_xor(dst_u[list(cand)], np.uint64(h)))
            hits += int((d <= NEAR).any())
    return {"checked": int(len(src)), "near": int(hits), "fraction": round(hits / len(src), 4)}


def stratified_val(labels, rng):
    val = np.zeros(len(labels), dtype=bool)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) < 2:
            continue
        k = max(1, int(round(VAL_FRAC * len(idx))))
        val[rng.choice(idx, size=k, replace=False)] = True
    return val


def run(task):
    d, o = DATA / task, OUT / task
    meta = json.loads((d / "meta.json").read_text())
    o.mkdir(parents=True, exist_ok=True)
    npz = next(d.glob("*_224.npz"), None)
    if npz is not None:
        z = np.load(npz)
        parts = {s: load_npz_split(z, s) for s in ("train", "val", "test")}
        shard_names = {s: [npz.name] for s in parts}
    else:
        parts, shard_names = {}, {}
        for s in ("train", "val", "test"):
            if sorted(d.glob(f"{s}-*.parquet")):
                ids, y, sha, dh, names = load_parquet_split(d, s)
                parts[s], shard_names[s] = (ids, y, sha, dh), names
    unlabeled = {}
    for s_ in list(parts):                        # label -1 = not annotated (Wake-Vision "person"): drop the rows
        ids, y, sha, dh = parts[s_]
        keep = y >= 0
        if not keep.all():
            unlabeled[s_] = int((~keep).sum())
            parts[s_] = ([ids[i] for i in np.flatnonzero(keep)], y[keep], [sha[i] for i in np.flatnonzero(keep)], dh[keep])
    tr_ids, tr_y, tr_sha, tr_dh = parts["train"]
    te_ids, te_y, te_sha, te_dh = parts["test"]
    rng = np.random.default_rng(SEED)
    if "val" in parts:
        va_ids, va_y, va_sha, va_dh = parts["val"]
        val_source = "published validation split"
        tr_keep = np.ones(len(tr_ids), dtype=bool)
        va_src = "val"
    else:
        vmask = stratified_val(tr_y, rng)
        va_ids = [tr_ids[i] for i in np.flatnonzero(vmask)]
        va_y, va_dh = tr_y[vmask], tr_dh[vmask]
        va_sha = [tr_sha[i] for i in np.flatnonzero(vmask)]
        tr_keep = ~vmask
        val_source = f"stratified {int(VAL_FRAC * 100)}% of train (seed {SEED})"
        va_src = "train"
    test_set = set(te_sha)
    va_keep = np.array([h not in test_set for h in va_sha], dtype=bool)
    val_set = {h for h, k in zip(va_sha, va_keep) if k}
    tr_in_test = np.array([h in test_set for h in tr_sha], dtype=bool)
    tr_in_val = np.array([h in val_set for h in tr_sha], dtype=bool)
    tr_final = tr_keep & ~tr_in_test & ~tr_in_val
    out = {
        "train": np.array([tr_ids[i] for i in np.flatnonzero(tr_final)], dtype=np.int64).reshape(-1, 2),
        "val": np.array([va_ids[i] for i in np.flatnonzero(va_keep)], dtype=np.int64).reshape(-1, 2),
        "test": np.array(te_ids, dtype=np.int64).reshape(-1, 2),
    }
    for s, a in out.items():
        np.save(o / f"{s}.npy", a)
    tr_dh_f, va_dh_f = tr_dh[tr_final], va_dh[va_keep]
    labels = {"train": tr_y[tr_final], "val": va_y[va_keep], "test": te_y}
    n_cls = int(max(int(v.max()) for v in labels.values() if len(v)) + 1)
    rep = {
        "task": task, "val_source": val_source, "val_rows_from": va_src, "shards": shard_names,
        "counts": {s: int(len(a)) for s, a in out.items()}, "n_classes": n_cls, "dropped_unlabeled": unlabeled,
        "classes_missing": {s: sorted(set(range(n_cls)) - set(map(int, labels[s]))) for s in labels},
        "removed_exact_duplicates": {"train_in_test": int((tr_keep & tr_in_test).sum()),
                                     "train_in_val": int((tr_keep & ~tr_in_test & tr_in_val).sum()),
                                     "val_in_test": int((~va_keep).sum())},
        "near_duplicates_kept (dHash<=2, sampled)": {"train_vs_test": near_pairs(tr_dh_f, te_dh), "val_vs_test": near_pairs(va_dh_f, te_dh),
                                            "train_vs_val": near_pairs(tr_dh_f, va_dh_f)},
    }
    assert not (set(tr_sha[i] for i in np.flatnonzero(tr_final)) & test_set)
    (o / "report.json").write_text(json.dumps(rep, indent=1))
    print(task, rep["counts"], rep["removed_exact_duplicates"], rep["near_duplicates_kept (dHash<=2, sampled)"], flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        if (OUT / t / "report.json").exists():
            continue
        run(t)
