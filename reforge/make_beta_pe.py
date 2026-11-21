#!/usr/bin/env python3
"""pe priorities (as dataset100/fb/phase1/beta_pe/100_iso_cts.json, 2026-10-04): the control that replaces beta (share of
val images the expert gets right AND the anchor gets wrong) with the product of the two marginals,
beta_raw_t = max(p_t * e_t, 1 / n_t), p = expert val accuracy, e = anchor val error; beta = p e - Cov(expert, anchor
correctness), so pe tests whether the paired information matters beyond the marginals. Normalised to mean 1. Keeps the
measure file's "n" / "anchor_dir", so reforge_pp.py's check_measure_source still ties it to its anchor.

  make_beta_pe.py <measure.json> [--out-dir D]   -> D/<stem>.json (default D = RUNS/beta_pe)
"""
import argparse
import json
from pathlib import Path

import config as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("measure")
    p.add_argument("--out-dir", default=str(C.RUNS / "beta_pe"))
    a = p.parse_args()
    src = Path(a.measure)
    d = json.loads(src.read_text())
    raw = {}
    for t in d["tasks"]:
        n = d["n_t"][t]
        pe = (d["expert_acc"][t] / 100.0) * (1.0 - d["a"][t] / 100.0)
        raw[t] = max(pe, 1.0 / n)
    mb = sum(raw.values()) / len(raw)
    out = {k: d[k] for k in ("n", "method", "anchor_dir", "tasks", "n_t", "a", "expert_acc") if k in d}
    out.update({"source_measure": str(src.resolve()),
                "beta_kind": "pe: beta_raw_t = max(p_t * e_t, 1 / n_t), p = expert val acc, e = anchor val error",
                "beta_raw": raw, "beta": {t: raw[t] / mb for t in raw}})
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / src.name).write_text(json.dumps(out, indent=1) + "\n")
    print(od / src.name)


if __name__ == "__main__":
    main()
