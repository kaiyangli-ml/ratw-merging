#!/usr/bin/env python3
"""Fingerprints of the strict train / val / test splits, to reproduce them exactly elsewhere (2026-09-29).

A split is splits/<task>/{train,val,test}.npy: rows (shard_id, row_in_shard) into data/<task>/ as written by
prep.py (parquet shards: image bytes + label; MedMNIST: the official <name>_224.npz, where row = array index).
The fingerprint of a row = first 8 bytes of SHA-1 of the stored image (parquet: the stored bytes; npz: the uint8 pixel
array, C order, as split.py hashes it) as uint64, plus its label as stored (before any label_values remap).

  splits_tool.py make    <task>...  -> splits/<task>/fingerprint.npz (+ fingerprint.json: per-split counts, digests)
  splits_tool.py verify  <task>...  -> checks that splits/<task>/*.npy address the same images and labels in the local
                                       data/<task>/ as the reference (per row with fingerprint.npz, else via the
                                       per-split SHA-256 digests in fingerprint.json); exit 1 on any mismatch
  splits_tool.py rebuild <task>...  -> (needs fingerprint.npz, the add-on archive) when verify fails because rows moved (another shard layout / row order after a
                                       fresh download), re-derives the indices by content: each shipped fingerprint is
                                       matched to a local row with the same fingerprint and label; writes the new
                                       indices (old ones kept as *.npy.orig) and reports fingerprints not found locally
Paths are relative to the package root (the parent of code/), or DS100_ROOT.
"""
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(os.environ.get("DS100_ROOT", Path(__file__).resolve().parents[1]))
SPLITS = ("train", "val", "test")


def fp(b):
    return int.from_bytes(hashlib.sha1(b).digest()[:8], "big")


def source(rep, split):
    return "train" if (split == "val" and rep["val_rows_from"] == "train") else split


class Data:
    """Row access to data/<task>/ (parquet shards or MedMNIST npz)."""

    def __init__(self, task):
        self.d = ROOT / "data" / task
        self.rep = json.loads((ROOT / "splits" / task / "report.json").read_text())
        self.npz = next(self.d.glob("*_224.npz"), None)
        self._z, self._tables = None, {}

    def rows(self, src):
        """All rows of a source split: list of ((shard, row), fingerprint, label)."""
        if self.npz is not None:
            z = self._z if self._z is not None else np.load(self.npz)
            self._z = z
            x, y = z[f"{src}_images"], z[f"{src}_labels"].reshape(len(z[f"{src}_labels"]), -1)[:, 0]
            return [((0, r), fp(np.ascontiguousarray(x[r]).tobytes()), int(y[r])) for r in range(len(x))]
        out = []
        for s, name in enumerate(self.rep["shards"][src]):
            t = pq.read_table(self.d / name, columns=["image", "label"])
            for r, (b, y) in enumerate(zip(t.column("image").to_pylist(), t.column("label").to_pylist())):
                out.append(((s, r), fp(b), int(y)))
        return out

    def at(self, src, idx):
        """Fingerprints and labels of the rows `idx` (array of (shard, row)) of a source split."""
        if self.npz is not None:
            z = self._z if self._z is not None else np.load(self.npz)
            self._z = z
            x, y = z[f"{src}_images"], z[f"{src}_labels"].reshape(len(z[f"{src}_labels"]), -1)[:, 0]
            return (np.array([fp(np.ascontiguousarray(x[r]).tobytes()) for _, r in idx], dtype=np.uint64),
                    np.array([int(y[r]) for _, r in idx], dtype=np.int64))
        f, l = [], []
        for s, r in idx:
            key = (src, int(s))
            if key not in self._tables:
                t = pq.read_table(self.d / self.rep["shards"][src][int(s)], columns=["image", "label"])
                self._tables[key] = (t.column("image").to_pylist(), t.column("label").to_pylist())
            b, y = self._tables[key][0][r], self._tables[key][1][r]
            f.append(fp(b))
            l.append(int(y))
        return np.array(f, dtype=np.uint64), np.array(l, dtype=np.int64)


def digest(f, l):
    return hashlib.sha256(f.astype(">u8").tobytes() + l.astype(">i8").tobytes()).hexdigest()


def make(task):
    D, sd = Data(task), ROOT / "splits" / task
    arrays, info = {}, {"task": task, "fingerprint": "first 8 bytes of SHA-1 of the stored image (npz: pixels), uint64"}
    for sp in SPLITS:
        f, l = D.at(source(D.rep, sp), np.load(sd / f"{sp}.npy"))
        arrays[f"{sp}_fp"], arrays[f"{sp}_label"] = f, l
        info[sp] = {"n": int(len(f)), "sha256": digest(f, l)}
    np.savez_compressed(sd / "fingerprint.npz", **arrays)
    (sd / "fingerprint.json").write_text(json.dumps(info, indent=1))
    print(task, {sp: info[sp]["n"] for sp in SPLITS}, flush=True)


def verify(task):
    """Per row against fingerprint.npz when it is present, otherwise against the per-split SHA-256 digests of
    fingerprint.json (a digest covers every row's fingerprint and label in order, so it is just as exact)."""
    D, sd = Data(task), ROOT / "splits" / task
    full = (sd / "fingerprint.npz").exists()
    ref = np.load(sd / "fingerprint.npz") if full else json.loads((sd / "fingerprint.json").read_text())
    ok = True
    for sp in SPLITS:
        try:
            f, l = D.at(source(D.rep, sp), np.load(sd / f"{sp}.npy"))
        except (IndexError, KeyError, FileNotFoundError) as e:
            print(f"{task} {sp}: rows not addressable locally ({type(e).__name__}: {e})")
            ok = False
            continue
        if full:
            bad = int(np.sum((f != ref[f"{sp}_fp"]) | (l != ref[f"{sp}_label"])))
            msg = f"{bad} mismatching" + ("" if bad else " (identical)")
        else:
            bad = int(len(f) != ref[sp]["n"] or digest(f, l) != ref[sp]["sha256"])
            msg = "digest mismatch" if bad else "0 mismatching (identical, digest)"
        ok = ok and not bad
        print(f"{task} {sp}: {len(f)} rows, {msg}", flush=True)
    return ok


def rebuild(task):
    D, sd = Data(task), ROOT / "splits" / task
    ref = np.load(sd / "fingerprint.npz")
    pool = {}
    for src in sorted({source(D.rep, sp) for sp in SPLITS}):
        pool[src] = defaultdict(list)
        for pos, f, l in D.rows(src):
            pool[src][(f, l)].append(pos)
    missing = 0
    for sp in SPLITS:
        src, new = source(D.rep, sp), []
        for f, l in zip(ref[f"{sp}_fp"].tolist(), ref[f"{sp}_label"].tolist()):
            cand = pool[src].get((f, l))
            if cand:
                new.append(cand.pop(0))           # each local row is used once (duplicates inside a split are real rows)
            else:
                missing += 1
        old = sd / f"{sp}.npy"
        if old.exists() and not (sd / f"{sp}.npy.orig").exists():
            old.rename(sd / f"{sp}.npy.orig")
        np.save(old, np.array(new, dtype=np.int64).reshape(-1, 2))
        print(f"{task} {sp}: {len(new)} of {len(ref[f'{sp}_fp'])} rows matched by content", flush=True)
    if missing:
        print(f"{task}: {missing} images of the shipped splits are not in the local download (the source changed?)")
    return missing == 0


if __name__ == "__main__":
    cmd, tasks = sys.argv[1], sys.argv[2:]
    if cmd == "make":
        for t in tasks:
            make(t)
    elif cmd in ("verify", "rebuild"):
        res = [verify(t) if cmd == "verify" else rebuild(t) for t in tasks]
        sys.exit(0 if all(res) else 1)
    else:
        sys.exit(__doc__)
