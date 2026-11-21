#!/usr/bin/env python3
"""local (2026-10-05, L/14 plan v3, batch 11): inputs of the fixed-parameter weight ablation of one (n, setting).
All entries use the native ReForge round-1 search result (wide box, 200 BO: <m>_<S>_wide_r1/result.json best.params:
3 scales + 12 lambdas), the same anchor (= reference R and regularisation centre A), the same collected statistics and
gamma 0.5; only the per-task weights of the closed form change (no BO):
  both       nsum  gamma 0.5  w = (beta^g / d) / mean          (ReForge++)
  beta_only  bsum  gamma 0.5  w = beta^g / mean
  resid_only nsum  gamma 0    w = (1 / d) / mean
  native     = the round-1 native model itself (identical anchor, params, inner sum): reused, not rebuilt
--signals adds, all nsum gamma 0.5 with another numerator (one beta file per entry, reforge_pp --fixed-params _beta_file):
  err (anchor val error e), pe (expert acc x anchor error), shuf1..3 (beta permuted over tasks), cal32/128/512 (beta on
  nested calibration subsets of the measured val images).
  fx_prep.py <n> --native R --measure M --out-dir O [--signals]  -> O/entries.json (+ O/beta_*/...)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = (("both", "nsum", 0.5), ("beta_only", "bsum", 0.5), ("resid_only", "nsum", 0.0))
SIGNALS = ("err", "pe", "shuf1", "shuf2", "shuf3", "cal32", "cal128", "cal512")


def labels(signals):
    return [b[0] for b in BASE] + (list(SIGNALS) if signals else [])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("n")
    p.add_argument("--native", required=True)
    p.add_argument("--measure", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--signals", action="store_true")
    a = p.parse_args()
    od, M = Path(a.out_dir), Path(a.measure)
    od.mkdir(parents=True, exist_ok=True)
    best = json.loads(Path(a.native).read_text())["best"]["params"]
    base = {k: v for k, v in best.items() if k.startswith(("scale_", "lambda_"))}
    assert len(base) == 15 and len(base) == len(best), sorted(best)
    E = [dict(base, _label=l, _inner=i, _gamma=g) for l, i, g in BASE]
    if a.signals:
        run = lambda *c: subprocess.run([sys.executable, *map(str, c)], check=True)  # noqa: E731
        run(HERE / "make_beta_err.py", M, "--out-dir", od / "beta_err")
        run(HERE / "make_beta_pe.py", M, "--out-dir", od / "beta_pe")
        run(HERE / "make_beta_shuffle.py", M, "--k", "1,2,3", "--out-dir", od / "beta_shuffle")
        run(HERE / "make_beta_subset.py", M, "--sizes", "32,128,512", "--out-dir", od / "beta_subset")
        files = {"err": od / "beta_err" / M.name, "pe": od / "beta_pe" / M.name,
                 **{f"shuf{k}": od / "beta_shuffle" / f"{M.stem}_perm{k}.json" for k in (1, 2, 3)},
                 **{f"cal{m}": od / "beta_subset" / f"{M.stem}_m{m}.json" for m in (32, 128, 512)}}
        for s in SIGNALS:
            assert files[s].is_file(), files[s]
            E.append(dict(base, _label=s, _inner="nsum", _gamma=0.5, _beta_file=str(files[s])))
    assert [e["_label"] for e in E] == labels(a.signals)
    (od / "entries.json").write_text(json.dumps(E, indent=1) + "\n")
    print(od / "entries.json", len(E), "entries")


if __name__ == "__main__":
    main()
