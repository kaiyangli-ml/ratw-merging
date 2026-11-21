#!/usr/bin/env python3
"""local (2026-10-07, plan P0-P4, P3 items 12 + 13 at 50 DF; user "跑"): fixed-reference component and signal entries.
Protocol (B/32): reference R = the native ReForge round-1 OUTPUT (<m>_DF_wide_r1); every signal (beta, error, 0-1 gap,
CE-gap) is measured on R against the fixed experts (measure_pp / measure_ce with --anchor-dir R). The build is ReForge's
r1 build: regularisation anchor A = the initial ISO-CTS anchor, R's own val-selected scales / lambdas and the same
collected statistics; only the per-task weights change (no BO). So the equal-weight entry rebuilds R itself.
d (the 1/d residual calibration) is evaluated by inner_solvers.solve_nsum at A, as in every ReForge++ build from A.
  item 12 (gamma = 0.5, the L/14 fixed exponent):   comp_eq (q = 1, weighted bsum path), comp_beta (beta^0.5),
                                                    comp_resid (1/d), comp_both (beta^0.5 / d)
  item 13 (val-selected per signal, beta-only bsum): beta_g<g>, err_g<g>, gap_g<g> for g in SIG_G;
                                                    ce_t<tau> = T softmax(g_t / tau), tau in CE_TAU (extended grid)
  signals (raw, all > 0; anbr_beta normalises s^g to mean 1):
    beta  = k_t / n_t                       (expert right AND R wrong; measure_pp's beta_raw)
    err   = max(#R wrong, 1) / n_t          (make_beta_err.py, B/32 control)
    gap   = max(acc_E - acc_R, 1 / n_t)     (floored 0-1 accuracy gap, never negative)
    CE-gap g_t = mean CE(R) - mean CE(E_t)  (measure_ce.py), q = T softmax(g / tau) (max subtracted, floored 1e-30)
  Every signal file is a plain {"beta": {task: raw}} json with its provenance under "source" (no "n" / "anchor_dir":
  the measure is on R, which is not in A's anchor chain, so check_measure_source would reject the measure file itself).
  fx_prep_p3.py --native R/result.json --measure M_R --ce CE_R --out-dir O  -> O/entries.json, O/sig/*.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

GAMMA_FIXED = 0.5
SIG_G = (0.25, 0.5, 1.0, 1.5, 2.0)
CE_TAU = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
COMP = ["comp_eq", "comp_beta", "comp_resid", "comp_both"]
SIGNALS = {s: [f"{s}_g{g:g}" for g in SIG_G] for s in ("beta", "err", "gap")}
SIGNALS["ce"] = [f"ce_t{t:g}" for t in CE_TAU]


def ce_weights(g, tau):
    v = np.asarray(g, dtype=np.float64) / tau
    w = np.maximum(np.exp(v - v.max()), 1e-30)
    return w / w.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--native", required=True)
    p.add_argument("--measure", required=True)
    p.add_argument("--ce", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    od = Path(a.out_dir)
    (od / "sig").mkdir(parents=True, exist_ok=True)
    nat = json.loads(Path(a.native).read_text())
    best = nat["best"]["params"]
    base = {k: v for k, v in best.items() if k.startswith(("scale_", "lambda_"))}
    assert len(base) == 15 and len(base) == len(best), sorted(best)
    M = json.loads(Path(a.measure).read_text())
    R = Path(nat["args"]["out"]).resolve()
    assert Path(M["anchor_dir"]).resolve() == R, (M["anchor_dir"], R)       # signals measured on R itself
    tasks = M["tasks"]
    CE = json.loads(Path(a.ce).read_text())
    src = {"reference_R": str(R), "measure": str(Path(a.measure).resolve()), "ce": str(Path(a.ce).resolve()),
           "anchor_A": nat["args"]["anchor_dir"], "params_from": str(Path(a.native).resolve())}
    n_t = M["n_t"]
    sig = {"beta": {t: float(M["beta_raw"][t]) for t in tasks},
           "err": {t: max(int(round(n_t[t] * (1 - M["a"][t] / 100))), 1) / n_t[t] for t in tasks},
           "gap": {t: max((M["expert_acc"][t] - M["a"][t]) / 100, 1 / n_t[t]) for t in tasks}}
    files = {}
    for s, v in sig.items():
        assert all(x > 0 for x in v.values()), s
        f = od / "sig" / f"{s}.json"
        f.write_text(json.dumps({"beta": v, "signal": s, "source": src}, indent=1) + "\n")
        files[s] = str(f)
    g = CE["g"] if "g" in CE else CE["gap"]
    g = [float(g[t]) for t in tasks]
    for tau in CE_TAU:
        f = od / "sig" / f"ce_t{tau:g}.json"
        f.write_text(json.dumps({"beta": dict(zip(tasks, ce_weights(g, tau).tolist())), "signal": f"ce tau {tau:g}",
                                 "source": src}, indent=1) + "\n")
        files[f"ce_t{tau:g}"] = str(f)
    E = [dict(base, _label="comp_eq", _inner="bsum", _gamma=0.0, _beta_file=files["beta"]),
         dict(base, _label="comp_beta", _inner="bsum", _gamma=GAMMA_FIXED, _beta_file=files["beta"]),
         dict(base, _label="comp_resid", _inner="nsum", _gamma=0.0, _beta_file=files["beta"]),
         dict(base, _label="comp_both", _inner="nsum", _gamma=GAMMA_FIXED, _beta_file=files["beta"])]
    for s in ("beta", "err", "gap"):
        for gm in SIG_G:
            E.append(dict(base, _label=f"{s}_g{gm:g}", _inner="bsum", _gamma=gm, _beta_file=files[s]))
    for tau in CE_TAU:
        E.append(dict(base, _label=f"ce_t{tau:g}", _inner="bsum", _gamma=1.0, _beta_file=files[f"ce_t{tau:g}"]))
    (od / "entries.json").write_text(json.dumps(E, indent=1) + "\n")
    (od / "protocol.json").write_text(json.dumps(dict(src, gamma_fixed=GAMMA_FIXED, sig_gammas=SIG_G, ce_taus=CE_TAU,
                                                      groups=dict(comp=COMP, **SIGNALS)), indent=1) + "\n")
    print(od / "entries.json", len(E), "entries; R", R)


if __name__ == "__main__":
    main()
