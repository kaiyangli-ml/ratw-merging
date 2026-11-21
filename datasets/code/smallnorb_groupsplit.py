#!/usr/bin/env python3
"""Group val for smallnorb_azimuth / smallnorb_elevation: hold out one toy instance per category (2026-09-30).

The official test uses toy instances 0,1,2,3,5 and train uses 4,6,7,8,9, so a random 10% of train shares toys with
train (val 100% vs test 28% for azimuth). Here every package train/val row (all from the source train split) is
matched to its TFDS smallnorb 2.0.0 train record by (dHash of the image, task label) to recover its instance;
val := instance 9 of every category, train := instances 4,6,7,8. test.npy is unchanged. Previous files are kept
as *.randval. Run with an environment that has tensorflow_datasets (TFDS data directory: $TFDS_DATA_DIR).
Usage: smallnorb_groupsplit.py smallnorb_azimuth smallnorb_elevation
"""
import collections
import hashlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from split import dhash_img  # noqa: E402

VAL_INSTANCE = 9
FIELD = {"smallnorb_azimuth": "label_azimuth", "smallnorb_elevation": "label_elevation"}


def pix(im):
    return hashlib.sha1(np.ascontiguousarray(np.asarray(im.convert("L"))).tobytes()).hexdigest()


def tfds_index():
    """(task, key, label) -> set of instances, for key = exact grey pixels and key = dHash."""
    import tensorflow_datasets as tfds
    ds = tfds.load("smallnorb", split="train", data_dir=os.environ.get("TFDS_DATA_DIR"))
    idx = collections.defaultdict(set)
    for ex in tfds.as_numpy(ds):
        im = Image.fromarray(ex["image"][:, :, 0])
        for task, f in FIELD.items():
            idx[(task, "p", pix(im), int(ex[f]))].add(int(ex["instance"]))
            idx[(task, "d", dhash_img(im), int(ex[f]))].add(int(ex["instance"]))
    return idx


def main(tasks):
    idx = tfds_index()
    for task in tasks:
        d, sd = ROOT / "data" / task, ROOT / "splits" / task
        rep = json.loads((sd / "report.json").read_text())
        assert rep["val_rows_from"] == "train", "already regrouped?"
        for f in ("train.npy", "val.npy", "report.json", "fingerprint.json", "fingerprint.npz"):
            if (sd / f).exists() and not (sd / f"{f}.randval").exists():
                shutil.copy2(sd / f, sd / f"{f}.randval")
        tables = [pq.read_table(d / n) for n in rep["shards"]["train"]]
        rows = np.concatenate([np.load(sd / "train.npy.randval"), np.load(sd / "val.npy.randval")])
        inst, amb, miss, by_pix = [], 0, 0, 0
        for s, r in rows:
            t = tables[s]
            b, y = t.column("image")[int(r)].as_py(), t.column("label")[int(r)].as_py()
            im = Image.open(io.BytesIO(b))
            c = idx.get((task, "p", pix(im), int(y)), set())
            by_pix += len(c) == 1
            if len(c) != 1:
                c = idx.get((task, "d", dhash_img(im), int(y)), set())
            if len(c) == 1:
                inst.append(next(iter(c)))
            else:
                amb += len(c) > 1
                miss += len(c) == 0
                inst.append(-1)
        inst = np.array(inst)
        ok = inst >= 0
        val = rows[inst == VAL_INSTANCE]
        train = rows[ok & (inst != VAL_INSTANCE)]
        np.save(sd / "train.npy", train)
        np.save(sd / "val.npy", val)
        rep.update({
            "val_source": f"group split: toy instance {VAL_INSTANCE} of every category (source train uses 4,6,7,8,9; test 0,1,2,3,5)",
            "counts": {"train": int(len(train)), "val": int(len(val)), "test": int(len(np.load(sd / "test.npy")))},
            "val_replaced_2026_09_30": {"previous_val_source": rep["val_source"], "instance_match": "TFDS smallnorb 2.0.0 train, key (exact grey pixels, label), else (dHash, label)",
                                        "rows_matched": int(ok.sum()), "rows_matched_by_exact_pixels": int(by_pix), "rows_ambiguous_dropped": int(amb), "rows_unmatched_dropped": int(miss),
                                        "instance_counts": {int(k): int(v) for k, v in zip(*np.unique(inst, return_counts=True))},
                                        "train_changed": True, "test_unchanged": True},
        })
        for k in [k for k in rep if k.startswith("near_dup")]:
            rep[f"{k} [for the previous random val]"] = rep.pop(k)
        (sd / "report.json").write_text(json.dumps(rep, indent=1))
        print(task, rep["counts"], rep["val_replaced_2026_09_30"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
