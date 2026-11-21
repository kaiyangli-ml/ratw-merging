#!/usr/bin/env python3
"""Shuffled-beta controls for ANB-R (as dataset100/fb/phase1/beta_shuffle/<n>_<m>_perm<k>.json, 2026-10-01).

beta of a measure_pp.py (or B/32 measure.py) output randomly reassigned to its tasks: for k = 1, 2, 3,
p = numpy.random.default_rng(k).permutation(T) over the file's "tasks" order and beta'[tasks[i]] = beta[tasks[p[i]]];
"fixed_points" = #{i : p[i] == i}. Use with reforge_pp.py refine --inner anbr --beta-file <out> --gamma 1 (the file has
no "n" / "anchor_dir", so check_measure_source passes it unchecked, as for the B/32 controls).

  make_beta_shuffle.py <measure.json> [--k 1,2,3] [--out-dir D]   -> D/<stem>_perm<k>.json (default D = RUNS/beta_shuffle)
"""
import argparse
import json
from pathlib import Path

import numpy as np


def shuffle(rec, k, label):
    tasks = rec["tasks"]
    b = [rec["beta"][t] for t in tasks]
    p = np.random.default_rng(k).permutation(len(tasks))
    return {"beta": {t: b[p[i]] for i, t in enumerate(tasks)},
            "note": f"beta of {label} randomly reassigned to tasks (numpy default_rng({k}).permutation); control for "
                    "whether the task-specific beta matters",
            "fixed_points": int(np.sum(p == np.arange(len(tasks))))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("measure")
    ap.add_argument("--k", default="1,2,3")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--label", default=None, help="source name in the note (default <parent dir>/<file name>)")
    a = ap.parse_args(argv)
    src = Path(a.measure)
    rec = json.loads(src.read_text())
    label = a.label or f"{src.resolve().parent.name}/{src.name}"
    if a.out_dir:
        out = Path(a.out_dir)
    else:
        import config as C
        out = C.RUNS / "beta_shuffle"
    out.mkdir(parents=True, exist_ok=True)
    for k in (int(x) for x in a.k.split(",")):
        f = out / f"{src.stem}_perm{k}.json"
        f.write_text(json.dumps(shuffle(rec, k, label), indent=1))
        print("wrote", f, flush=True)


if __name__ == "__main__":
    main()
