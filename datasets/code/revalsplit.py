#!/usr/bin/env python3
"""Replace a task's val with its group-held-out validation split in data/<task>/val-*.parquet (2026-09-30).

train.npy and test.npy are NOT changed, so checkpoints trained on the old train stay valid and have never seen the
new val. New val rows whose exact image (SHA-1 of stored bytes) is in the task's train or test rows are dropped
from val (never from train). Rows with label < 0 are dropped (Wake-Vision "not annotated"). The previous
val.npy / report.json / fingerprint.* are kept as *.randval (once), then fingerprint.* is regenerated.
Usage: revalsplit.py <task> "<description of the new val source>"
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def shard_hashes(d, names):
    out = []
    for n in names:
        col = pq.read_table(d / n, columns=["image"]).column("image")
        out.append([hashlib.sha1(b).hexdigest() for b in col.to_pylist()])
    return out


def main(task, desc):
    d, sd = ROOT / "data" / task, ROOT / "splits" / task
    rep = json.loads((sd / "report.json").read_text())
    for f in ("val.npy", "report.json", "fingerprint.json", "fingerprint.npz"):
        if (sd / f).exists() and not (sd / f"{f}.randval").exists():
            shutil.copy2(sd / f, sd / f"{f}.randval")
    old = json.loads((sd / "report.json.randval").read_text())
    tr_names, te_names = old["shards"]["train"], old["shards"]["test"]
    tr_h, te_h = shard_hashes(d, tr_names), shard_hashes(d, te_names)
    used = {tr_h[s][r] for s, r in np.load(sd / "train.npy")} | {te_h[s][r] for s, r in np.load(sd / "test.npy")}
    va_names = sorted(p.name for p in d.glob("val-*.parquet"))
    assert va_names, f"no val-*.parquet in {d}"
    ids, n_dup, n_unl, labels = [], 0, 0, []
    for si, n in enumerate(va_names):
        t = pq.read_table(d / n)
        for r, (b, y) in enumerate(zip(t.column("image").to_pylist(), t.column("label").to_pylist())):
            if y < 0:
                n_unl += 1
            elif hashlib.sha1(b).hexdigest() in used:
                n_dup += 1
            else:
                ids.append((si, r)); labels.append(y)
    val = np.array(ids, dtype=np.int64).reshape(-1, 2)
    np.save(sd / "val.npy", val)
    n_cls = rep["n_classes"]
    rep.update({
        "val_source": desc, "val_rows_from": "val",
        "shards": {"train": tr_names, "val": va_names, "test": te_names},
        "counts": {"train": int(len(np.load(sd / "train.npy"))), "val": int(len(val)), "test": int(len(np.load(sd / "test.npy")))},
        "val_replaced_2026_09_30": {"previous_val_source": old["val_source"], "previous_val_count": old["counts"]["val"],
                                    "new_val_dropped_exact_dup_of_train_or_test": n_dup, "new_val_dropped_unlabeled": n_unl,
                                    "train_and_test_unchanged": True},
    })
    rep["classes_missing"]["val"] = sorted(set(range(n_cls)) - set(labels))
    for k in [k for k in rep if k.startswith("near_dup")]:
        rep[f"{k} [for the previous random val]"] = rep.pop(k)
    (sd / "report.json").write_text(json.dumps(rep, indent=1))
    subprocess.run([sys.executable, str(ROOT / "code" / "splits_tool.py"), "make", task], check=True)
    print(task, "val", len(val), "dropped dup", n_dup, "unlabeled", n_unl, "missing classes", rep["classes_missing"]["val"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
