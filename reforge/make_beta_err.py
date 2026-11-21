#!/usr/bin/env python3
"""Anchor-error priorities (as dataset100/fb/phase1/beta_err/100_iso_cts.json, 2026-10-02): the control that replaces
beta (share of val images the expert gets right and the anchor gets wrong) with the anchor's val error rate,
beta_raw_t = max(#val images the anchor gets wrong, 1) / n_t (same smoothing), normalised to mean 1. Keeps the measure
file's "n" / "anchor_dir", so reforge_pp.py's check_measure_source still ties it to its anchor.

  make_beta_err.py <measure.json> [--out-dir D]   -> D/<stem>.json (default D = RUNS/beta_err)
"""
import argparse
import json
from pathlib import Path

import config as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("measure")
    p.add_argument("--out-dir", default=str(C.RUNS / "beta_err"))
    a = p.parse_args()
    src = Path(a.measure)
    d = json.loads(src.read_text())
    raw = {}
    for t in d["tasks"]:
        n = d["n_t"][t]
        wrong = n * (1.0 - d["a"][t] / 100.0)
        assert abs(wrong - round(wrong)) < 1e-6, (t, wrong)
        raw[t] = max(int(round(wrong)), 1) / n
    mb = sum(raw.values()) / len(raw)
    out = {k: d[k] for k in ("n", "method", "anchor_dir", "tasks", "n_t", "a") if k in d}
    out.update({"source_measure": str(src.resolve()),
                "beta_kind": "anchor_error: beta_raw_t = max(#val images the anchor gets wrong, 1) / n_t",
                "beta_raw": raw, "beta": {t: raw[t] / mb for t in raw}})
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / src.name).write_text(json.dumps(out, indent=1) + "\n")
    print(od / src.name)


if __name__ == "__main__":
    main()
