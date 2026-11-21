#!/usr/bin/env python3
"""local (2026-10-05, L/14 plan v3, E1): beta measured on nested calibration subsets of the val images that
measure_pp.py scored. From the per-sample correctness strings of a measure_pp.py output ("correct": expert / anchor,
val-subset order): for every task one fixed order numpy.random.default_rng(seed).permutation(n_t), and for each size m
the first min(m, n_t) images of it (nested: 32 within 128 within 512 within all); k_t(m) = #images the expert gets right
and the anchor gets wrong; beta_raw = max(k, 1) / m_t (measure_pp's smoothing), normalised to mean 1.
Size 'all' reproduces the measure file's beta exactly (checked). Keeps "n" / "anchor_dir", so
reforge_pp.py's check_measure_source ties each file to its anchor. Logs the tasks where the k = 0 floor triggers.
  make_beta_subset.py <measure.json> --sizes 32,128,512 [--seed 0] --out-dir D   -> D/<stem>_m<m>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def subset_beta(d, m, seed):
    raw, ks, ms, floor = {}, {}, {}, []
    for t in d["tasks"]:
        e, a = d["correct"]["expert"][t], d["correct"]["anchor"][t]
        n = len(e)
        assert n == len(a) == d["n_t"][t], t
        idx = np.random.default_rng(seed).permutation(n)[: (n if m is None else min(m, n))]
        k = sum(1 for i in idx if e[i] == "1" and a[i] == "0")
        ks[t], ms[t] = k, len(idx)
        if k == 0:
            floor.append(t)
        raw[t] = max(k, 1) / len(idx)
    mb = sum(raw.values()) / len(raw)
    return raw, {t: raw[t] / mb for t in raw}, ks, ms, floor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("measure")
    p.add_argument("--sizes", default="32,128,512")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    src = Path(a.measure)
    d = json.loads(src.read_text())
    _, b_all, k_all, _, _ = subset_beta(d, None, a.seed)
    for t in d["tasks"]:                                  # size 'all' == the measure file (same k, same beta)
        assert k_all[t] == d["k"][t], (t, k_all[t], d["k"][t])
        assert abs(b_all[t] - d["beta"][t]) < 1e-12, (t, b_all[t], d["beta"][t])
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for m in [int(x) for x in a.sizes.split(",")]:
        raw, beta, ks, ms, floor = subset_beta(d, m, a.seed)
        out = {k: d[k] for k in ("n", "method", "anchor_dir", "tasks") if k in d}
        out.update({"source_measure": str(src.resolve()), "subset": {"size": m, "seed": a.seed, "nested": True},
                    "beta_kind": f"beta on the first min({m}, n_t) images of permutation(seed) of the measured val subset",
                    "m_t": ms, "k": ks, "floor_tasks": floor, "beta_raw": raw, "beta": beta})
        f = od / f"{src.stem}_m{m}.json"
        f.write_text(json.dumps(out, indent=1) + "\n")
        print(f, f"floor triggered on {len(floor)} tasks")


if __name__ == "__main__":
    main()
