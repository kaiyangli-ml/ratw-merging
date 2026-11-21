#!/usr/bin/env python3
"""local (2026-10-05, L/14 plan v3, L3 + local pair): entries of the 20 DA fixed-reference signal grid.
Reference R = regularisation centre A = the initial anchor (ISO-CTS), lambda / scale = the native wide round-1 run's
val-selected params (<m>_DA_wide_r1, index L032), same collected statistics; only the per-task weights change (no BO).
So the equal-weight candidate is that native r1 model itself (consistency check: beta_g0 vs its val).
  beta side (bsum, w = beta^g / mean):        g in 0, 0.25, 0.5, 1, 1.5, 2          labels beta_g<g>
  CE-gap side (bsum gamma 1 on q):            q = T softmax(g_t / tau), tau in inf (= beta_g0, shared), 10, 3, 1, 0.3, 0.1
                                                                                     labels ce_t<tau>
  local pair (phase 2, cheap): both_g0.5 (nsum gamma 0.5), resid (nsum gamma 0 = 1/d)
  fx_prep_l3.py --native R --measure M --ce CE.json --out-dir O   -> O/entries.json, O/ce_w/tau<tau>.json
  fx_prep_l3.py --native R --measure M --cal 32,64,128 --out-dir O -> O/entries.json (E1 calibration size, phase 2):
      beta on nested subsets of the measured val images (make_beta_subset.py), each as beta-only (bsum gamma 0.5) and
      Both (nsum gamma 0.5), plus the full-sample pair calall_beta / calall_both; same params / reference
  fx_prep_l3.py --native R --measure M --both-grid --out-dir O   (v3g) Both at gamma 0 .. 2 (BOTH_SIDE), same params
  fx_prep_l3.py --pair-from R3 --pair-anchor A --pair-beta B --out-dir O   (v3g) local pair at a chain's round-3
      reference: R3 = that round's result.json (its args must name anchor A and beta file B); entries pair_nsum (Both) and
      pair_bsum (beta-only) with R3's selected scales / lambdas / gamma -> one of them rebuilds R3's own model
"""
import subprocess
import sys
import argparse
import json
from pathlib import Path

import numpy as np

BETA_G = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
CE_TAU = (10.0, 3.0, 1.0, 0.3, 0.1)
BETA_SIDE = [f"beta_g{g:g}" for g in BETA_G]
CE_SIDE = ["beta_g0"] + [f"ce_t{t:g}" for t in CE_TAU]     # weak -> strong; tau = inf shares the equal-weight model
BOTH_SIDE = [f"both_g{g:g}" for g in BETA_G]                # v3g: matched-gamma Both grid (both_g0 = 1/d only)


def ce_weights(g, tau):
    """T softmax(g / tau) with the max subtracted (mean exactly 1 up to rounding); tau = inf -> 1."""
    v = np.asarray(g, dtype=np.float64) / tau
    w = np.exp(v - v.max())
    w = np.maximum(w, 1e-30)   # 2026-10-06: keep every weight positive in float32 (the closed form asserts w > 0); a no-op
    return w / w.mean()        # for the n=20 / 50 grids (smallest raw weight there ~1e-21), active only at n=100 tau 0.1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--native")
    p.add_argument("--measure")
    p.add_argument("--both-grid", action="store_true")
    p.add_argument("--pair-from")
    p.add_argument("--pair-anchor")
    p.add_argument("--pair-beta")
    p.add_argument("--ce")
    p.add_argument("--cal")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    od = Path(a.out_dir)
    (od / "ce_w").mkdir(parents=True, exist_ok=True)
    if a.pair_from:
        r = json.loads(Path(a.pair_from).read_text())
        assert Path(r["args"]["anchor_dir"]).resolve() == Path(a.pair_anchor).resolve(), (r["args"]["anchor_dir"], a.pair_anchor)
        assert Path(r["args"]["beta_file"]).resolve() == Path(a.pair_beta).resolve(), (r["args"]["beta_file"], a.pair_beta)
        bp = r["best"]["params"]
        base = {k: v for k, v in bp.items() if k.startswith(("scale_", "lambda_"))}
        assert len(base) == 15, sorted(bp)
        g = float(bp["gamma"]) if "gamma" in bp else float(r["gt"]["gamma"])
        E = [dict(base, _label="pair_nsum", _inner="nsum", _gamma=g), dict(base, _label="pair_bsum", _inner="bsum", _gamma=g)]
        (od / "entries.json").write_text(json.dumps(E, indent=1) + "\n")
        print(od / "entries.json", "pair at gamma", g, "source inner", r["args"]["inner"])
        return
    best = json.loads(Path(a.native).read_text())["best"]["params"]
    base = {k: v for k, v in best.items() if k.startswith(("scale_", "lambda_"))}
    assert len(base) == 15 and len(base) == len(best), sorted(best)
    if a.both_grid:
        E = [dict(base, _label=f"both_g{g:g}", _inner="nsum", _gamma=g) for g in BETA_G]
        (od / "entries.json").write_text(json.dumps(E, indent=1) + "\n")
        print(od / "entries.json", len(E), "entries")
        return
    if a.cal:
        sizes = [int(x) for x in a.cal.split(",")]
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "make_beta_subset.py"), a.measure,
                        "--sizes", a.cal, "--out-dir", str(od / "beta_subset")], check=True)
        E = []
        for m in sizes:
            f = str(od / "beta_subset" / f"{Path(a.measure).stem}_m{m}.json")
            E += [dict(base, _label=f"cal{m}_beta", _inner="bsum", _gamma=0.5, _beta_file=f),
                  dict(base, _label=f"cal{m}_both", _inner="nsum", _gamma=0.5, _beta_file=f)]
        E += [dict(base, _label="calall_beta", _inner="bsum", _gamma=0.5),
              dict(base, _label="calall_both", _inner="nsum", _gamma=0.5)]
        (od / "entries.json").write_text(json.dumps(E, indent=1) + "\n")
        print(od / "entries.json", len(E), "entries")
        return
    M, CE = json.loads(Path(a.measure).read_text()), json.loads(Path(a.ce).read_text())
    assert CE["anchor_dir"] == M["anchor_dir"] and CE["tasks"] == M["tasks"]
    tasks = M["tasks"]
    E = [dict(base, _label=f"beta_g{g:g}", _inner="bsum", _gamma=g) for g in BETA_G]
    for tau in CE_TAU:
        w = ce_weights([CE["g"][t] for t in tasks], tau)
        f = od / "ce_w" / f"tau{tau:g}.json"
        f.write_text(json.dumps({"n": M["n"], "method": M.get("method"), "anchor_dir": M["anchor_dir"], "tasks": tasks,
                                 "source_ce": a.ce, "tau": tau, "beta_kind": "CE-gap weights T softmax(g/tau)",
                                 "beta_raw": dict(zip(tasks, w.tolist())), "beta": dict(zip(tasks, w.tolist())),
                                 "w_max": float(w.max()), "w_median": float(np.median(w)),
                                 "w_eff_n": float(w.sum() ** 2 / (w ** 2).sum())}, indent=1))
        E.append(dict(base, _label=f"ce_t{tau:g}", _inner="bsum", _gamma=1.0, _beta_file=str(f)))
    E += [dict(base, _label="both_g0.5", _inner="nsum", _gamma=0.5), dict(base, _label="resid", _inner="nsum", _gamma=0.0)]
    (od / "entries.json").write_text(json.dumps(E, indent=1) + "\n")
    print(od / "entries.json", len(E), "entries")


if __name__ == "__main__":
    main()
