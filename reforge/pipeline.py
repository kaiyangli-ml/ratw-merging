#!/usr/bin/env python3
"""The whole run as ONE job DAG: baselines (baselines_jobs.plan) + ReForge (anchors, rounds, measure, ANB-R, controls),
with batch selection, static checks, the claim-based runner of baselines_jobs.py, a summary and a pack command.
Same scheme as the original ViT-B/32 runs (dataset100/fb submit_clean*.sh,
phase1/submit_gamma.sh, submit_gamma_rounds.sh, submit_controls.sh, submit_unscaled.sh); names of the run
directories are the B/32 ones.

Batches (per task set n in --sets; m in the ReForge anchors = MB_ANCHORS, default iso_cts only; S in {DF (--setting
free), DA (assisted)}):
  1 core   all baselines (baselines_jobs groups core + defaults + extra: grids, gridext points, WUDI long points, edge
           rules (L/14), FusionBench default rows, pretrained, simple average, TSV-M / Consensus TA / TIES / Breadcrumbs /
           LOT / ACE-Merging (added 2026-10-01); RegMean stays a baseline) -> anchors anchor_<m> (finalize selection, --no-test: bitwise the tuned model, whose test is
           tuned_<m>/report.json) -> original ReForge (inner sum) <m>_<S>_r1 -> _r2 -> _r3
           -> measure beta at the round-0 anchors (RUNS/measure_1a/<n>_<m>.json)
           -> ReForge++ = normalised beta-sum (inner nsum, main method since 2026-10-03), three-round chains for
              gamma 0.5 and 1: <m>_<S>_NSUMg<g> -> measure at r1 (RUNS/measure_rounds/<n>_<m>_<S>_nsum<g>_r1/) ->
              <m>_<S>_NSUMg<g>_r2 -> measure at r2 -> <m>_<S>_NSUMg<g>_r3   (gamma chosen on val r3; tie -> 0.5)
  2 mechanism  the 2x2 {raw, normalised error} x {equal, beta}: <m>_<S>_NSUMg0[_r2,_r3] (weights 1/D_t(C) only, beta
           unused, no re-measure) and the plain beta-sum <m>_<S>_BSUMg0.5[_r2,_r3] (inner bsum, re-measured);
           at n = 100: one round with 600 BO trials, <m>_<S>_r1_bo600 (sum) and <m>_<S>_NSUMg0.5_bo600
  3 controls  n = 100: shuffled beta <m>_<S>_NSUMg0.5_shuf<k> (k = 1, 2, 3), anchor-error priorities
           <m>_<S>_NSUMerr_g0.5 (make_beta_err.py), pe priorities <m>_<S>_NSUMpe_g0.5 (make_beta_pe.py), stale beta
           <m>_<S>_NSUMg0.5_r2_staleb (r2 from NSUMg0.5 with measure_1a), scale-only <m>_SCALEONLY (inner ident); every n: gamma frontier
           round 1 <m>_<S>_NSUMg0.25, _NSUMg2; n = 20 unscaled (--scale-range 1.0,1.0): <m>_<S>_SUM_s1_r1..r3 and
           <m>_<S>_NSUMg0.5_s1_bfz_r1..r3 (beta frozen at measure_1a)
  4 seeds  (optional, expensive) n = 100: BO seeds 1, 2 of both main chains, <m>_<S>_seed<s>_r1..r3 (sum) and
           <m>_<S>_NSUMg0.5_seed<s>[_r2,_r3]
  5 transfer  (optional; reweight_transfer.py, B/32 fb/phase3/reweight_transfer_20261003) the ReForge++ task weights
           in the native aggregation objectives of RegMean / LOT / WUDI, fixed-parameter screen per n and method m:
           reference rwref_<n>_<m> (= tuned_<m> bitwise, RUNS/<n>/reweight/ref_<m>) -> beta at it rwbeta_<n>_<m>
           (measure_pp.py -> RUNS/reweight_beta/<n>_<m>.json) -> rwfix_<n>_<m> (variants beta / error / both, gamma 0.5,
           the reference's own hyper-parameters; LOT needs the per-task statistics rwlotstats_<task>) -> test + report
           of RUNS/<n>/rwfix_<m>_<variant>/ (baseline = tuned_<m>/report.json)
  6 transfer HPO  (optional, after / with 5) each of the 4 variants re-tuned on val (ValCache) over the B/32 grids:
           rwhpo_<n>_<m>_<group> (RegMean examples128/256/512/1024; LOT all; WUDI <variant>_g<gamma>, 10 trajectories)
           -> rwfin_<n>_<m> (val-best per variant) -> test + report of RUNS/<n>/rwhpo_<m>_<variant>/
  7 wide search  every n, DF/DA: the two main three-round chains with the widened BO box scale [0,2], lambda
           [1e-4,100] (MB_WIDE_SCALE / MB_WIDE_LAMBDA): <m>_<S>_wide_r1..r3 (sum) and <m>_<S>_NSUMg0.5_wide[_r2,_r3]
           (beta re-measured, measure_rounds/..._nsum0.5_wide_r{1,2}); B/32 range pilot: one round of sum at n=100 DF
           59.78 -> 61.77 test.
  ANB-R (inner anbr) is no longer in the DAG: on B/32 it equals nsum within noise (code and tests kept).
  No NBeta / NB (fixed eta) runs in any batch (user decision 2026-10-01; the nb inner stays in the code). No RegMean++.
  ReForge anchors (user decision 2026-10-01): ISO-CTS only; the RegMean-anchor series is stopped. MB_ANCHORS=iso_cts,regmean
  re-enables it (every ReForge job above for m = regmean, plus the (regmean, DA) seed cell).
Every refine: seed 0 (unless a seed control), --trials 200, --scale-range 1.0,1.3 (unless unscaled), --lambda-range
0.0001,1.0 (600 trials for *_bo600), final test (FusionBench taskpool semantics) after the BO.
A selection of batches is closed under dependencies: e.g. --batch 2 alone also plans (and runs, unless done) the
baselines of the anchor methods, the anchors and measure_1a it needs.

  pipeline.py plan    [--batch 1,2,3[,4,5,6]] [--sets 20,50,100] [--tv-tasks all|sets] [--only RE] [--write F] [--check]
                      job counts per kind / batch / set; --check verifies the DAG (every dependency planned, acyclic,
                      every input path produced by a transitive dependency, no NBeta / NB / RegMean++ job)
  pipeline.py run     [--batch ...] [--sets ...] [--tv-tasks ...] [--max-hours H] [--cpu-only] [--only RE] [--retry-failed]
                      claim-and-run loop (baselines_jobs.run; one process per GPU; see baselines_jobs.py)
  pipeline.py status  [--batch ...] [--sets ...]
  pipeline.py summary [--sets ...]        RUNS/SUMMARY.md, RUNS/summary.csv, RUNS/per_task.csv (B/32 metrics)
  pipeline.py pack    --out F.tar.gz      every small result file (json / md / csv / optuna.db / logs), no weights
Environment: config.py (BACKBONE, MB_DATA, MB_WORK, MB_RUNS, ...), baselines_jobs.py (MB_VAL_CHUNK, MB_TEST_CHUNK,
MB_EDGE_RULES, MB_HOST_MEM_GB, ...), MB_NB_STORE (pinned | host | memmap; --nb-store of the ANB-R / bsum runs, default
pinned) with MB_NB_STORE_DIR (local disk; memmap files go to <dir>/<run name>_<n>), MB_BO_TRIALS (tests only;
default 200), MB_ANCHORS (ReForge anchor methods, comma-separated subset of regmean,iso_cts; default iso_cts),
MB_WUDI_SHARDS (also shards the WUDI variants of batches 5-6 by key), MB_RW_SMALL_GRID (tests only: tiny batch-6 grids).
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines_jobs as B  # noqa: E402
import config as C  # noqa: E402

PY = sys.executable
ANCHOR_METHODS = ("regmean", "iso_cts")                              # the B/32 anchors (order of the B/32 runs)
SETTINGS = (("DF", "free"), ("DA", "assisted"))
MAIN_INNER = "nsum"                    # ReForge++ main inner since 2026-10-03 (normalised beta-sum; B/32 == ANB-R within noise)
BATCH1_GAMMAS = (0.5, 1.0)             # three-round chains in batch 1; gamma chosen on val (r3, mean over the cells), tie -> 0.5
FRONTIER_GAMMAS = (0.25, 2.0)          # batch 3, round 1
SHUFFLE_KS = (1, 2, 3)
# sets of the 600-BO (batch 2), shuffled beta / anchor-error / scale-only (batch 3) and seed (batch 4) runs; the
# environment overrides are for the CPU toy test (tests/toy_e2e.py), which runs n = 20 only
CONTROL_SETS = tuple(os.environ.get("MB_CONTROL_SETS", "100").split(","))
SEED_SETS = tuple(os.environ.get("MB_SEED_SETS", "100").split(","))


def seed_cells(methods):
    """BO-seed (anchor, setting) cells at SEED_SETS (batch 4): (iso_cts, DF) and (iso_cts, DA); MB_ANCHORS=iso_cts,regmean
    adds the RegMean cells."""
    return [(m, S) for m in methods for S, _ in SETTINGS]
SEEDS = (1, 2)
UNSCALED_SETS = ("20",)                                               # submit_unscaled.sh: n = 20 only
ROUNDS = (1, 2, 3)
LAMBDA_RANGE = "0.0001,1.0"
SCALE_RANGE = "1.0,1.3"
# batch 7: widened ReForge search box (B/32 range pilot 2026-10-03, n=100 DF, one round of original ReForge, 200 trials:
# test 59.78 with scale [1,1.3] / lambda [1e-4,1]; 60.69 / 61.43 / 61.77 with scale [0,2] and lambda up to 1 / 10 / 100).
# Overridable when the B/32 lambda-1000 follow-up settles the upper end.
WIDE_SCALE_RANGE = os.environ.get("MB_WIDE_SCALE", "0.0,2.0")
WIDE_LAMBDA_RANGE = os.environ.get("MB_WIDE_LAMBDA", "0.0001,100.0")


def trials():
    return int(os.environ.get("MB_BO_TRIALS", "200"))


def anchors():
    """ReForge anchor methods: MB_ANCHORS (comma-separated subset of ANCHOR_METHODS), default iso_cts only."""
    want = [x.strip() for x in os.environ.get("MB_ANCHORS", "iso_cts").split(",") if x.strip()]
    bad = sorted(set(want) - set(ANCHOR_METHODS))
    assert want and not bad, f"MB_ANCHORS: unknown / empty {bad or want}; allowed {ANCHOR_METHODS}"
    return tuple(m for m in ANCHOR_METHODS if m in want)


def gname(g):
    return f"{g:g}"


# ------------------------------------------------------------------------------------------------ paths
def reforge_dir(n, name):
    return C.RUNS / str(n) / "reforge" / name


def anchor_dir(n, m):
    return reforge_dir(n, f"anchor_{m}")


def measure_file(n, m):
    return C.RUNS / "measure_1a" / f"{n}_{m}.json"


def round_measure_dir(n, m, s, k, tag="nsum0.5"):
    """beta re-measured at round k's model of the chain `tag` (B/32: phase1/measure_rounds/<n>_<m>_<S>_<tag>_r<k>)."""
    return C.RUNS / "measure_rounds" / f"{n}_{m}_{s}_{tag}_r{k}"


def beta_err_file(n, m):
    return C.RUNS / "beta_err" / f"{n}_{m}.json"


def beta_pe_file(n, m):
    return C.RUNS / "beta_pe" / f"{n}_{m}.json"


def shuffle_file(n, m, k):
    return C.RUNS / "beta_shuffle" / f"{n}_{m}_perm{k}.json"


# ------------------------------------------------------------------------------------------------ host RAM estimates
# Host-RAM estimates (GB) per job, for the optional MB_HOST_MEM_GB gate of the runner. Basis (L/14, n = 100; scaled by
# T = n / 100 where the term grows with the task count and by the backbone's parameter ratio where it is weights):
# fp32 val cache of the set kept by load_val (76 797 images x 0.60 MB = 46 GB), fp16 ValCache (23 GB, pinned on a
# 48 GB GPU), stacked task vectors V (302 M params x T x 4 B = 121 GB) and DA second moments G (191 GB) of the non-sum
# inners minus about 20 GB that the Placement keeps on a 48 GB GPU. Estimates, not measurements.
PARAM_RATIO = {"l14": 1.0, "b32": 84.9 / 302.0}[C.BACKBONE]


def mem_gb(j):
    n = str(j.get("n", "100"))
    T = int(n) / 100.0 if n in C.ALL_SETS else 1.0                   # t814: + 8 / 14
    w = PARAM_RATIO
    k, i = j["kind"], j["id"]
    if k == "prep":
        return 10
    if k in ("grams", "fisher"):
        return 4 + 10 * w
    if k == "merge":
        return 6 + (25 if ("regmean" in i or "fisher" in i or "ties" in i or "consensus" in i) else 10) * w * max(T, 0.2)
    if k in ("val", "tall"):
        return 6 + 46 * T
    if k in ("test", "fxtest"):
        return 12
    if k in ("select", "report", "shuffle"):
        return 1
    if k == "anchor":
        return 4 + 6 * w
    if k == "lotstats":                    # one expert + 64 exemplars on the GPU; G_t (2 GB at L/14) on the host
        return 8 + 6 * w
    if k == "reweight":
        if j.get("shard"):                 # WUDI key shard: one key's V on the host
            return 6 + 4 * w * T
        # ValCache (pinned at n = 100) + reference / artifact / 3 deployed variants + per-key method temporaries
        # (RegMean: T Grams + T experts of one key + FusionBench's T products; LOT: 4 x (lhs, rhs) of one key)
        return 10 + 23 * T + 8 * w + 16 * w * T
    if k == "hpo":
        base = 10 + 23 * T + 4 * w
        if j.get("method") == "regmean":   # 70 candidate task vectors of one Gram size held at once + per-key temporaries
            return base + 85 * w + 16 * w * T
        if j.get("method") == "lot":       # 10 candidate task vectors
            return base + 13 * w + 4 * w * T
        return base + 6 * w + 4 * w * T    # WUDI: one trajectory point assembled at a time
    if k == "measure":
        return 8 + 23 * T + 3 * w
    if k == "refine":
        base = 10 + 23 * T + 3 * w
        if j.get("inner") == "sum":
            return base
        # non-sum inners: collect fills host buffers with every V_t (and G_t) before the Placement moves part of
        # them to the GPU, so the peak is base + V + G (afterwards about 20 GB less on a 48 GB GPU)
        if j.get("nb_store") == "memmap":      # local: V_t / G_t live in the memmap files (page cache, reclaimable)
            return base + 10
        return base + 121 * w * T + (191 * w * T if j.get("setting") == "assisted" else 0)
    return 8


# ------------------------------------------------------------------------------------------------ ReForge jobs
def _job(id_, kind, argv, deps, batch, n, gpu=True, inputs=(), outputs=(), **kw):
    return {"id": id_, "kind": kind, "argv": [str(a) for a in argv], "deps": list(deps), "gpu": gpu, "batch": batch,
            "n": str(n), "inputs": [str(x) for x in inputs], "outputs": [str(x) for x in outputs], **kw}


def refine_job(n, name, anchor_job, anchor_path, setting, inner, batch, beta=None, gamma=None, beta_job=None,
               seed=0, scale_range=SCALE_RANGE, search_eta=False, n_trials=None, lambda_range=LAMBDA_RANGE,
               no_test=False, search_gamma=None):
    out = reforge_dir(n, name)
    argv = [PY, HERE / "reforge_pp.py", "refine", n, "--anchor-dir", anchor_path, "--setting", setting, "--inner", inner]
    if search_eta:
        argv.append("--nb-search-eta")
    if beta is not None:
        argv += ["--beta-file", beta, "--gamma", gname(gamma)]
        if search_gamma:                      # local (batch 9): gamma as a BO variable
            argv += ["--search-gamma", search_gamma]
    argv += ["--seed", seed, "--trials", n_trials or trials(), "--scale-range", scale_range, "--lambda-range", lambda_range]
    store = None
    if inner != "sum":
        store = os.environ.get("MB_NB_STORE", "pinned")
        if setting == "assisted" and os.environ.get("MB_NB_STORE_DA"):   # local: store override for DA runs only
            store = os.environ["MB_NB_STORE_DA"]
        argv += ["--nb-store", store]
        if store == "memmap":
            argv += ["--nb-store-dir", Path(os.environ["MB_NB_STORE_DIR"]) / f"{name}_{n}"]
    if os.environ.get("MB_GPU_RESERVE"):      # local: GiB kept free for activations (L/14 needs > the default 16); placement only
        argv += ["--gpu-reserve", os.environ["MB_GPU_RESERVE"]]
    if no_test:                               # local (batch 8): rounds without a final test
        argv.append("--no-test")
    argv += ["--out", out]
    deps = [anchor_job] + ([beta_job] if beta_job else [])
    inputs = [anchor_path] + ([beta] if beta is not None else [])
    return _job(f"rf_{n}_{name}", "refine", argv, deps, batch, n, inputs=inputs, outputs=[out], inner=inner,
                setting=setting, run=name, nb_store=store)


# local batch 11 (2026-10-05, L/14 plan v3): fixed-parameter weight ablation (both / beta_only / resid_only at the native
# round-1 params, 4 cells), behaviour-signal controls + calibration subsets (2 cells), per-sample test predictions of
# every model involved (anchor, native r1, ReForge++ gamma-searched r1, the fixed entries) and the experts' own test
# accuracies under the same protocol. Native at the fixed params = the native r1 model (reused).
FX_SETS = ("20", "50", "100")
FX_SIGNAL_CELLS = (("20", "DF"), ("100", "DA"))
FX_CHUNKS = {"20": 1, "50": 2, "100": 4}


def fx_dir(n, m, S):
    return C.RUNS / "fx" / f"{n}_{m}_{S}"


def fx_jobs(n, METHODS):
    """local batch 11, plan v3 (2026-10-05)."""
    import fx_prep_l3
    J = []
    if n not in FX_SETS:
        return J
    K = FX_CHUNKS[n]

    def test(tag, extra, deps, out, inputs=()):
        for c in range(K):
            J.append(_job(f"fxtest_{n}_{tag}_c{c}", "fxtest",
                          [PY, HERE / "test_anchor.py", n, *extra, "--out", out / f"c{c}.json", "--preds", out / f"c{c}.npz",
                           "--chunk", f"{c}/{K}"], deps, 11, n, inputs=inputs, outputs=[out / f"c{c}.json"]))

    if n in ("20", "100"):
        test("experts", ["--expert"], [], C.RUNS / "fx" / f"{n}_experts" / "test")      # L1: experts' own test acc
    if n == "50":                                     # local batch 13 (2026-10-07): P3 items 12 + 13, 50 DF
        import fx_prep_p3
        for m in METHODS:
            nat, S, setting = f"{m}_DF_wide_r1", "DF", "free"
            Rd, O = reforge_dir(n, nat), C.RUNS / "fx" / f"{n}_{m}_DF_P3"
            MR = C.RUNS / "measure_rounds" / f"{n}_{m}_DF_wide_r1" / f"{n}_{m}.json"
            CR = O / "ce.json"
            J.append(_job(f"measure_{n}_{m}_DF_wide_r1", "measure",
                          [PY, HERE / "measure_pp.py", n, m, "--anchor-dir", Rd, "--out-dir", MR.parent],
                          [f"rf_{n}_{nat}"], 13, n, inputs=[Rd], outputs=[MR]))
            J.append(_job(f"measurece_{n}_{m}_DF_wide_r1", "measure",
                          [PY, HERE / "measure_ce.py", n, m, "--measure", MR, "--anchor-dir", Rd, "--out", CR],
                          [f"measure_{n}_{m}_DF_wide_r1"], 13, n, inputs=[MR], outputs=[CR]))
            pj = _job(f"fxprep_{n}_{m}_DF_P3", "shuffle",
                      [PY, HERE / "fx_prep_p3.py", "--native", Rd / "result.json", "--measure", MR, "--ce", CR,
                       "--out-dir", O], [f"measurece_{n}_{m}_DF_wide_r1"], 13, n, gpu=False,
                      inputs=[Rd, MR, CR], outputs=[O / "entries.json"])
            J.append(pj)
            A, Aj, M = anchor_dir(n, m), f"anchor_{n}_{m}", measure_file(n, m)
            j = refine_job(n, f"{m}_DF_P3", Aj, A, setting, MAIN_INNER, 13, beta=M, gamma=0.5,
                           beta_job=f"measure_{n}_r0", scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE)
            j["argv"] += ["--fixed-params", str(O / "entries.json"), "--fixed-save-all"]
            j["deps"].append(pj["id"])
            j["inputs"].append(str(O / "entries.json"))
            J.append(j)
            fx = reforge_dir(n, f"{m}_DF_P3") / "fixed.json"
            groups = [(c, [c]) for c in fx_prep_p3.COMP] + [(f"sig_{k}", v) for k, v in fx_prep_p3.SIGNALS.items()]
            for side, labs in groups:
                test(f"{m}_DF_P3_{side}", ["--fixed-select", fx, "--labels", ",".join(labs)], [j["id"]], O / "test" / side)
    if n in ("20", "100"):                            # local batch 14 (2026-10-13): ViT-B/32 fixed ReForge round (F8)
        import fx_prep_b32

        def test14(tag, extra, deps, out, inputs=()):
            for c in range(K):
                J.append(_job(f"fxtest_{n}_{tag}_c{c}", "fxtest",
                              [PY, HERE / "test_anchor.py", n, *extra, "--out", out / f"c{c}.json", "--preds",
                               out / f"c{c}.npz", "--chunk", f"{c}/{K}"], deps, 14, n, inputs=inputs,
                              outputs=[out / f"c{c}.json"]))

        for m in METHODS:
            A, Aj, M = anchor_dir(n, m), f"anchor_{n}_{m}", measure_file(n, m)
            for S, setting in SETTINGS:
                nat = f"{m}_{S}_wide_r1"
                Rd, O = reforge_dir(n, nat), C.RUNS / "fx" / f"{n}_{m}_{S}_B32F"
                MR = C.RUNS / "measure_rounds" / f"{n}_{m}_{S}_wide_r1" / f"{n}_{m}.json"
                CR = O / "ce.json"
                J.append(_job(f"measure_{n}_{m}_{S}_wide_r1", "measure",
                              [PY, HERE / "measure_pp.py", n, m, "--anchor-dir", Rd, "--out-dir", MR.parent],
                              [f"rf_{n}_{nat}"], 14, n, inputs=[Rd], outputs=[MR]))
                J.append(_job(f"measurece_{n}_{m}_{S}_wide_r1", "measure",
                              [PY, HERE / "measure_ce.py", n, m, "--measure", MR, "--anchor-dir", Rd, "--out", CR],
                              [f"measure_{n}_{m}_{S}_wide_r1"], 14, n, inputs=[MR], outputs=[CR]))
                pj = _job(f"fxprep_{n}_{m}_{S}_B32F", "shuffle",
                          [PY, HERE / "fx_prep_b32.py", "--native", Rd / "result.json", "--ref-dir", Rd, "--measure", MR,
                           "--ce", CR, "--out-dir", O], [f"measurece_{n}_{m}_{S}_wide_r1"], 14, n, gpu=False,
                          inputs=[Rd, MR, CR], outputs=[O / "entries.json"])
                J.append(pj)
                j = refine_job(n, f"{m}_{S}_B32F", Aj, A, setting, MAIN_INNER, 14, beta=M, gamma=0.5,
                               beta_job=f"measure_{n}_r0", scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE)
                j["argv"] += ["--fixed-params", str(O / "entries.json"), "--fixed-save-all", "--ref-dir", str(Rd)]
                j["deps"].append(pj["id"])
                j["inputs"].append(str(O / "entries.json"))
                J.append(j)
                fx = reforge_dir(n, f"{m}_{S}_B32F") / "fixed.json"
                for side, labs in fx_prep_b32.TEST_GROUPS.items():
                    test14(f"{m}_{S}_B32F_{side}", ["--fixed-select", fx, "--labels", ",".join(labs)], [j["id"]],
                           O / "test" / side)
    if n not in ("20", "50", "100"):                  # v3d: L3 at 50; v3f: 100 DF
        return J
    for m in METHODS:                                  # L3 (20 DA, v3b + 20 DF), E1, D2
        A, Aj, M = anchor_dir(n, m), f"anchor_{n}_{m}", measure_file(n, m)
        ce = C.RUNS / "fx" / f"{n}_{m}_DA_L3" / "ce.json"     # R0 / expert CE: setting-independent, shared
        J.append(_job(f"measurece_{n}_{m}", "measure", [PY, HERE / "measure_ce.py", n, m, "--measure", M, "--out", ce],
                      [f"measure_{n}_r0"], 11, n, inputs=[M], outputs=[ce]))
        if n == "20":
            test(f"{m}_anchor", ["--model-dir", A], [Aj], C.RUNS / "fx" / f"{n}_{m}_anchor" / "test")
        for S, setting in SETTINGS:
            if n == "100" and S != "DF":               # v3f: n=100 L3 for DF only
                continue
            nat = f"{m}_{S}_wide_r1"
            kinds = (("L3", C.RUNS / "fx" / f"{n}_{m}_{S}_L3"),) + \
                ((("CAL", C.RUNS / "fx" / f"{n}_{m}_{S}_CAL"),) if n == "20" else ())
            for kind, O in kinds:
                extra = ["--ce", ce] if kind == "L3" else ["--cal", "32,64,128"]
                deps = [f"rf_{n}_{nat}", f"measure_{n}_r0"] + ([f"measurece_{n}_{m}"] if kind == "L3" else [])
                pj = _job(f"fxprep_{n}_{m}_{S}_{kind}", "shuffle",
                          [PY, HERE / "fx_prep_l3.py", "--native", reforge_dir(n, nat) / "result.json", "--measure", M,
                           *extra, "--out-dir", O], deps, 11, n, gpu=False, inputs=[reforge_dir(n, nat), M],
                          outputs=[O / "entries.json"])
                J.append(pj)
                j = refine_job(n, f"{m}_{S}_{kind}", Aj, A, setting, MAIN_INNER, 11, beta=M, gamma=0.5,
                               beta_job=f"measure_{n}_r0", scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE)
                j["argv"] += ["--fixed-params", str(O / "entries.json"), "--fixed-save-all"]
                j["deps"].append(pj["id"])
                j["inputs"].append(str(O / "entries.json"))
                J.append(j)
                fx = reforge_dir(n, f"{m}_{S}_{kind}") / "fixed.json"
                if kind == "L3":
                    groups = (("beta", fx_prep_l3.BETA_SIDE), ("ce", fx_prep_l3.CE_SIDE), ("both", ["both_g0.5"]),
                              ("resid", ["resid"]))
                else:
                    groups = tuple((l, [l]) for sz in ("32", "64", "128", "all") for l in (f"cal{sz}_beta", f"cal{sz}_both"))
                for side, labs in groups:
                    test(f"{m}_{S}_{kind}_{side}", ["--fixed-select", fx, "--labels", ",".join(labs)], [j["id"]],
                         O / "test" / side)
            if n == "20":                              # v3g: matched-gamma Both grid + local pairs at r3 references
                O = C.RUNS / "fx" / f"{n}_{m}_{S}_L3B"
                pj = _job(f"fxprep_{n}_{m}_{S}_L3B", "shuffle",
                          [PY, HERE / "fx_prep_l3.py", "--native", reforge_dir(n, nat) / "result.json", "--measure", M,
                           "--both-grid", "--out-dir", O], [f"rf_{n}_{nat}", f"measure_{n}_r0"], 11, n, gpu=False,
                          inputs=[reforge_dir(n, nat), M], outputs=[O / "entries.json"])
                J.append(pj)
                j = refine_job(n, f"{m}_{S}_L3B", Aj, A, setting, MAIN_INNER, 11, beta=M, gamma=0.5,
                               beta_job=f"measure_{n}_r0", scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE)
                j["argv"] += ["--fixed-params", str(O / "entries.json"), "--fixed-save-all"]
                j["deps"].append(pj["id"])
                J.append(j)
                test(f"{m}_{S}_L3B_bothsel", ["--fixed-select", reforge_dir(n, f"{m}_{S}_L3B") / "fixed.json", "--labels",
                                              ",".join(fx_prep_l3.BOTH_SIDE)], [j["id"]], O / "test" / "bothsel")
                for base, tag in (("NSUMgS_wide", "nsumgs_wide"), ("BSUMgS_wide", "bsumgs_wide")):
                    r3, ref = f"{m}_{S}_{base}_r3", reforge_dir(n, f"{m}_{S}_{base}_r2")
                    bf = round_measure_dir(n, m, S, 2, tag) / f"{n}_{m}.json"
                    O = C.RUNS / "fx" / f"{n}_{m}_{S}_PAIR_{tag}"
                    pj = _job(f"fxprep_{n}_{m}_{S}_PAIR_{tag}", "shuffle",
                              [PY, HERE / "fx_prep_l3.py", "--pair-from", reforge_dir(n, r3) / "result.json", "--pair-anchor",
                               ref, "--pair-beta", bf, "--out-dir", O], [f"rf_{n}_{r3}"], 11, n, gpu=False,
                              inputs=[reforge_dir(n, r3)], outputs=[O / "entries.json"])
                    J.append(pj)
                    j = refine_job(n, f"{m}_{S}_PAIR_{tag}", f"rf_{n}_{m}_{S}_{base}_r2", ref, setting, MAIN_INNER, 11,
                                   beta=bf, gamma=0.5, beta_job=f"measure_{n}_{m}_{S}_{tag}_r2",
                                   scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE)
                    j["argv"] += ["--fixed-params", str(O / "entries.json"), "--fixed-save-all"]
                    j["deps"].append(pj["id"])
                    J.append(j)
                    for lab in ("pair_nsum", "pair_bsum"):
                        test(f"{m}_{S}_PAIR_{tag}_{lab}", ["--fixed-select", reforge_dir(n, f"{m}_{S}_PAIR_{tag}") / "fixed.json",
                                                            "--labels", lab], [j["id"]], O / "test" / lab)
            for tag, run in () if n != "20" else (("native_r1", f"{m}_{S}_wide_r1"), ("native_r3", f"{m}_{S}_wide_r3"),
                             ("both_r1", f"{m}_{S}_NSUMgS_wide"), ("both_r3", f"{m}_{S}_NSUMgS_wide_r3"),
                             ("bonly_r3", f"{m}_{S}_BSUMgS_wide_r3")):
                test(f"{m}_{S}_d2_{tag}", ["--model-dir", reforge_dir(n, run)], [f"rf_{n}_{run}"],
                     C.RUNS / "fx" / f"{n}_{m}_{S}_d2" / tag)
    return J


def reforge_jobs(n, select_job, batches):
    """ReForge jobs of one set (all batches; the caller filters). select_job(m) -> id of the final select job.
    Main method (2026-10-03): the normalised beta-sum (inner nsum); ANB-R is no longer in the DAG (code kept)."""
    n = str(n)
    J = []
    METHODS = anchors()
    for m in METHODS:
        sel = B.tuned_dir(n, m) / "selected.json"
        J.append(_job(f"anchor_{n}_{m}", "anchor", [PY, HERE / "reforge_pp.py", "anchor", n, m, "--no-test"],
                      [select_job(m)], 1, n, gpu=False, inputs=[sel], outputs=[anchor_dir(n, m)]))
    mfiles = [measure_file(n, m) for m in METHODS]
    J.append(_job(f"measure_{n}_r0", "measure",
                  [PY, HERE / "measure_pp.py", n, *METHODS, "--out-dir", C.RUNS / "measure_1a"],
                  [f"anchor_{n}_{m}" for m in METHODS], 1, n, inputs=[anchor_dir(n, m) for m in METHODS],
                  outputs=mfiles))

    def chain(m, S, setting, base, inner, batch, gamma=None, tag=None, remeasure=True, seed=0, scale_range=SCALE_RANGE,
              rounds=ROUNDS, sum_names=None, lambda_range=LAMBDA_RANGE, n_trials=None, test_rounds=None,
              search_gamma=None):
        """r1 at the round-0 anchor (beta = measure_1a), then r2, r3 with the previous round's deployed model as the
        anchor; beta re-measured at that model (remeasure) or kept at measure_1a (gamma 0 / beta frozen)."""
        A, Aj, M = anchor_dir(n, m), f"anchor_{n}_{m}", measure_file(n, m)
        prev, prev_j = A, Aj
        for k in rounds:
            name = sum_names(k) if sum_names else (base if k == 1 else f"{base}_r{k}")
            if inner == "sum":
                j = refine_job(n, name, prev_j, prev, setting, "sum", batch, seed=seed, scale_range=scale_range,
                               lambda_range=lambda_range, n_trials=n_trials,
                               no_test=test_rounds is not None and k not in test_rounds)
            else:
                if k == 1 or not remeasure:
                    bf, bj = M, f"measure_{n}_r0"
                else:
                    md = round_measure_dir(n, m, S, k - 1, tag)
                    mj = _job(f"measure_{n}_{m}_{S}_{tag}_r{k - 1}", "measure",
                              [PY, HERE / "measure_pp.py", n, m, "--anchor-dir", prev, "--out-dir", md],
                              [prev_j], batch, n, inputs=[prev], outputs=[md / f"{n}_{m}.json"])
                    J.append(mj)
                    bf, bj = md / f"{n}_{m}.json", mj["id"]
                j = refine_job(n, name, prev_j, prev, setting, inner, batch, beta=bf, gamma=gamma, beta_job=bj,
                               seed=seed, scale_range=scale_range, lambda_range=lambda_range, n_trials=n_trials,
                               no_test=test_rounds is not None and k not in test_rounds, search_gamma=search_gamma)
            J.append(j)
            prev, prev_j = reforge_dir(n, name), j["id"]

    for m in METHODS:
        A, Aj, M = anchor_dir(n, m), f"anchor_{n}_{m}", measure_file(n, m)
        for S, setting in SETTINGS:
            # batch 1: original ReForge (inner sum) rounds 1-3
            chain(m, S, setting, None, "sum", 1, sum_names=lambda k: f"{m}_{S}_r{k}")
            # batch 1: ReForge++ (nsum) three-round chains, gamma 0.5 and 1, beta re-measured each round
            for g in BATCH1_GAMMAS:
                chain(m, S, setting, f"{m}_{S}_NSUMg{gname(g)}", MAIN_INNER, 1, gamma=g, tag=f"nsum{gname(g)}")
            # batch 2: the 2x2 {raw, normalised} x {equal, beta}: nsum gamma 0 (1 / D_t(C) only; beta unused, so no
            # re-measure) and the plain beta-sum (bsum gamma 0.5, re-measured), both r1-r3
            chain(m, S, setting, f"{m}_{S}_NSUMg0", MAIN_INNER, 2, gamma=0.0, remeasure=False)
            chain(m, S, setting, f"{m}_{S}_BSUMg0.5", "bsum", 2, gamma=0.5, tag="bsum0.5")
            if n in CONTROL_SETS:
                # batch 2: one round with 3 x the BO trials at the round-0 anchor (vs three rounds of 200)
                J.append(refine_job(n, f"{m}_{S}_r1_bo600", Aj, A, setting, "sum", 2, n_trials=3 * trials()))
                J.append(refine_job(n, f"{m}_{S}_NSUMg0.5_bo600", Aj, A, setting, MAIN_INNER, 2, beta=M, gamma=0.5,
                                    beta_job=f"measure_{n}_r0", n_trials=3 * trials()))
                # batch 3: shuffled beta, anchor-error priorities (round 1)
                for k in SHUFFLE_KS:
                    J.append(refine_job(n, f"{m}_{S}_NSUMg0.5_shuf{k}", Aj, A, setting, MAIN_INNER, 3,
                                        beta=shuffle_file(n, m, k), gamma=0.5, beta_job=f"shuffle_{n}_{m}"))
                J.append(refine_job(n, f"{m}_{S}_NSUMerr_g0.5", Aj, A, setting, MAIN_INNER, 3, beta=beta_err_file(n, m),
                                    gamma=0.5, beta_job=f"betaerr_{n}_{m}"))
                # batch 3: pe priorities (product of the marginals; 2026-10-04)
                J.append(refine_job(n, f"{m}_{S}_NSUMpe_g0.5", Aj, A, setting, MAIN_INNER, 3, beta=beta_pe_file(n, m),
                                    gamma=0.5, beta_job=f"betape_{n}_{m}"))
                # batch 3: stale vs refreshed beta at the same intermediate model: round 2 from the batch-1 NSUMg0.5 r1
                # model with the ROUND-0 beta (measure_1a), to compare with <m>_<S>_NSUMg0.5_r2 (beta re-measured)
                r1 = f"{m}_{S}_NSUMg0.5"
                J.append(refine_job(n, f"{m}_{S}_NSUMg0.5_r2_staleb", f"rf_{n}_{r1}", reforge_dir(n, r1), setting,
                                    MAIN_INNER, 3, beta=M, gamma=0.5, beta_job=f"measure_{n}_r0"))
            # batch 3: gamma frontier, round 1
            for g in FRONTIER_GAMMAS:
                J.append(refine_job(n, f"{m}_{S}_NSUMg{gname(g)}", Aj, A, setting, MAIN_INNER, 3, beta=M, gamma=g,
                                    beta_job=f"measure_{n}_r0"))
            # batch 3: unscaled chains at n = 20 (submit_unscaled.sh; nsum replaces ANB-R, beta frozen at measure_1a)
            if n in UNSCALED_SETS:
                chain(m, S, setting, None, "sum", 3, scale_range="1.0,1.0", sum_names=lambda k: f"{m}_{S}_SUM_s1_r{k}")
                chain(m, S, setting, None, MAIN_INNER, 3, gamma=0.5, remeasure=False, scale_range="1.0,1.0",
                      sum_names=lambda k: f"{m}_{S}_NSUMg0.5_s1_bfz_r{k}")
            # batch 4 (optional, expensive): BO seeds 1, 2 of the two main three-round chains
            if n in SEED_SETS and (m, S) in seed_cells(METHODS):
                for sd in SEEDS:
                    chain(m, S, setting, None, "sum", 4, seed=sd, sum_names=lambda k: f"{m}_{S}_seed{sd}_r{k}")
                    chain(m, S, setting, f"{m}_{S}_NSUMg0.5_seed{sd}", MAIN_INNER, 4, gamma=0.5,
                          tag=f"nsum0.5_seed{sd}", seed=sd)
            # batch 7: the two main three-round chains with the widened search box (WIDE_SCALE_RANGE, WIDE_LAMBDA_RANGE)
            chain(m, S, setting, None, "sum", 7, scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE,
                  sum_names=lambda k: f"{m}_{S}_wide_r{k}")
            chain(m, S, setting, f"{m}_{S}_NSUMg0.5_wide", MAIN_INNER, 7, gamma=0.5, tag="nsum0.5_wide",
                  scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE)
            # local batch 8 (user 2026-10-04): the same two wide chains as 12 rounds x 50 BO trials, beta re-measured
            # before every nsum round; final test only after rounds 3, 6, 9, 12
            R12, T12 = tuple(range(1, 13)), {3, 4, 6, 9, 12}   # local: + 4 (4 x 50 BO checkpoint)
            chain(m, S, setting, None, "sum", 8, scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE,
                  sum_names=lambda k: f"{m}_{S}_wide12x50_r{k}", rounds=R12, n_trials=50, test_rounds=T12)
            chain(m, S, setting, f"{m}_{S}_NSUMg0.5_wide12x50", MAIN_INNER, 8, gamma=0.5, tag="nsum0.5_wide12x50",
                  scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE, rounds=R12, n_trials=50,
                  test_rounds=T12)
            # local batch 9 (user 2026-10-04): batch 8's nsum chain with gamma searched by BO in [0, 2] each round
            chain(m, S, setting, f"{m}_{S}_NSUMgS_wide12x50", MAIN_INNER, 9, gamma=0.5, tag="nsumgs_wide12x50",
                  scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE, rounds=R12, n_trials=50,
                  test_rounds=T12, search_gamma="0.0,2.0")
            # local batch 10 (user 2026-10-04): nsum with gamma searched by BO in [0, 2], 3 rounds x 200 (as batch 7)
            chain(m, S, setting, f"{m}_{S}_NSUMgS_wide", MAIN_INNER, 10, gamma=0.5, tag="nsumgs_wide",
                  scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE, search_gamma="0.0,2.0")
            # local batch 11, plan v3 L5 (2026-10-05): three-round beta-only chain (inner bsum, no 1/d), 20 DA only
            if n in ("20", "50"):                      # local batch 12 (2026-10-06): BO seeds of the wide chains
                for sd in ((1, 2) if n == "20" else (1,)):  # n=50 (v3i): seed 1, native + ReForge++ only
                    chain(m, S, setting, None, "sum", 12, seed=sd, scale_range=WIDE_SCALE_RANGE,
                          lambda_range=WIDE_LAMBDA_RANGE, sum_names=lambda k, sd=sd: f"{m}_{S}_wide_seed{sd}_r{k}")
                    chain(m, S, setting, f"{m}_{S}_NSUMgS_wide_seed{sd}", MAIN_INNER, 12, gamma=0.5,
                          tag=f"nsumgs_wide_seed{sd}", seed=sd, scale_range=WIDE_SCALE_RANGE,
                          lambda_range=WIDE_LAMBDA_RANGE, search_gamma="0.0,2.0")
                    if n != "20" and S != "DF":                # n=50 (v3j): beta-only seed 1 at DF only
                        continue
                    chain(m, S, setting, f"{m}_{S}_BSUMgS_wide_seed{sd}", "bsum", 12, gamma=0.5,
                          tag=f"bsumgs_wide_seed{sd}", seed=sd, scale_range=WIDE_SCALE_RANGE,
                          lambda_range=WIDE_LAMBDA_RANGE, search_gamma="0.0,2.0")
            if n == "100" and S == "DA":               # local batch 13 (2026-10-07): gamma searched in [0, 3]
                chain(m, S, setting, f"{m}_{S}_NSUMgS3_wide", MAIN_INNER, 14, gamma=0.5, tag="nsumgs3_wide",
                      scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE, search_gamma="0.0,3.0")
            # local batch 14 (2026-10-13): ViT-B/32 paper protocol (App. A box, ReForge++ gamma in [0, 3]); b32 re-run
            g3 = dict(scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE)
            if not (n == "100" and S == "DA"):         # n=100 DA: the relabelled batch-13 chain above
                chain(m, S, setting, f"{m}_{S}_NSUMgS3_wide", MAIN_INNER, 14, gamma=0.5, tag="nsumgs3_wide",
                      search_gamma="0.0,3.0", **g3)
            chain(m, S, setting, f"{m}_{S}_BSUMgS3_wide", "bsum", 14, gamma=0.5, tag="bsumgs3_wide",
                  search_gamma="0.0,3.0", **g3)
            if n == "100":                             # B/32: BO seeds 1, 2 of the ReForge chain and of ReForge++
                for sd in (1, 2):
                    chain(m, S, setting, None, "sum", 14, seed=sd,
                          sum_names=lambda k, sd=sd: f"{m}_{S}_wide_seed{sd}_r{k}", **g3)
                    chain(m, S, setting, f"{m}_{S}_NSUMgS3_wide_seed{sd}", MAIN_INNER, 14, gamma=0.5,
                          tag=f"nsumgs3_wide_seed{sd}", seed=sd, search_gamma="0.0,3.0", **g3)
            R12b, T12b = tuple(range(1, 13)), {3, 4, 8, 12}   # tab:app-long rounds 4/8/12 (+3 = 150 trials, tier 2)
            chain(m, S, setting, None, "sum", 14, sum_names=lambda k: f"{m}_{S}_w12x50_r{k}", rounds=R12b,
                  n_trials=50, test_rounds=T12b, **g3)
            chain(m, S, setting, f"{m}_{S}_NSUMgS3_w12x50", MAIN_INNER, 14, gamma=0.5, tag="nsumgs3_w12x50",
                  rounds=R12b, n_trials=50, test_rounds=T12b, search_gamma="0.0,3.0", **g3)
            chain(m, S, setting, f"{m}_{S}_NSUMg0.5_w12x50", MAIN_INNER, 14, gamma=0.5, tag="nsum0.5_w12x50",
                  rounds=R12b, n_trials=50, test_rounds=T12b, **g3)
            chain(m, S, setting, f"{m}_{S}_NSUMg0.5_w1x200", MAIN_INNER, 14, gamma=0.5, tag="nsum0.5_w1x200",
                  rounds=(1,), **g3)
            if n in ("20", "50") or (n == "100" and S == "DF"):  # v3b 20 DF; v3c 50 DF; v3d 50 DA; v3e 100 DF
                chain(m, S, setting, f"{m}_{S}_BSUMgS_wide", "bsum", 11, gamma=0.5, tag="bsumgs_wide",
                      scale_range=WIDE_SCALE_RANGE, lambda_range=WIDE_LAMBDA_RANGE, search_gamma="0.0,2.0")
        if n in CONTROL_SETS:
            # batch 3: scale-only control (inner ident: modules stay at the anchor, only the 3 scales are searched;
            # no reconstruction statistics, so one run per anchor, setting free)
            J.append(refine_job(n, f"{m}_SCALEONLY", Aj, A, "free", "ident", 3))
            J.append(_job(f"shuffle_{n}_{m}", "shuffle",
                          [PY, HERE / "make_beta_shuffle.py", M, "--k", ",".join(map(str, SHUFFLE_KS)),
                           "--out-dir", C.RUNS / "beta_shuffle"],
                          [f"measure_{n}_r0"], 3, n, gpu=False, inputs=[M],
                          outputs=[shuffle_file(n, m, k) for k in SHUFFLE_KS]))
            J.append(_job(f"betaerr_{n}_{m}", "shuffle",
                          [PY, HERE / "make_beta_err.py", M, "--out-dir", C.RUNS / "beta_err"],
                          [f"measure_{n}_r0"], 3, n, gpu=False, inputs=[M], outputs=[beta_err_file(n, m)]))
            J.append(_job(f"betape_{n}_{m}", "shuffle",
                          [PY, HERE / "make_beta_pe.py", M, "--out-dir", C.RUNS / "beta_pe"],
                          [f"measure_{n}_r0"], 3, n, gpu=False, inputs=[M], outputs=[beta_pe_file(n, m)]))
    return fx_jobs(n, METHODS) + J                      # local batch 11 first (runner priority inside the ReForge group)


# ------------------------------------------------------------------------------------------------ reweighting transfer
RW_METHODS = ("regmean", "lot", "wudi")          # reweight_transfer.METHODS
RW_SMALL_METHODS = ("regmean", "lot")           # t814: batches 5 / 6 at config.SMALL_SETS
RW_VARIANTS = tuple(v for v in ("beta", "error", "both")  # local 2026-10-08: MB_RW_MODES subset (default all)
                    if v in os.environ.get("MB_RW_MODES", "baseline,beta,error,both").split(","))           # built variants (baseline = the reference itself)


def rw_small():
    return os.environ.get("MB_RW_SMALL_GRID") == "1"


def reweight_jobs(sets, base, select_job):
    """Batches 5 (fixed-parameter screen) and 6 (independent HPO) of the reweighting transfer (reweight_transfer.py)
    for every n in `sets`; base = the baseline jobs (prep / grams ids). select_job(n, m) -> the final select job id."""
    import reweight_transfer as RW
    small = rw_small()
    sg = ["--small-grid"] if small else []
    tchunk = int(os.environ.get("MB_TEST_CHUNK", "10"))
    wshards = int(os.environ.get("MB_WUDI_SHARDS", "1"))
    ts = C.task_sets()
    prep_tv = next(j["id"] for j in base if j["kind"] == "prep" and j["id"].startswith("prep_tv_"))
    prep_val = next(j["id"] for j in base if j["kind"] == "prep" and j["id"].startswith("prep_val_"))
    gram_jobs = {}                                    # (task, size) -> job id
    for j in base:
        if j["kind"] == "grams":
            t, sizes = j["argv"][2], j["argv"][j["argv"].index("--sizes") + 1]
            for k in sizes.split(","):
                gram_jobs.setdefault((t, int(k)), j["id"])
    J = []
    order = C.all_tasks()
    union = sorted({t for n in sets for t in ts[n]}, key=order.index)
    for t in union:                                    # per-task LOT statistics, shared by every n (batch 5)
        J.append(_job(f"rwlotstats_{t}", "lotstats", [PY, HERE / "reweight_transfer.py", "lotstats", t], [prep_tv], 5,
                      "all", outputs=[RW.lot_stats_path(t)]))
    extra_grams = {}                                   # Gram sizes batch 6 needs that no baseline job computes
    for n in sets:
        for t in ts[n]:
            for k in RW.grid("EXAMPLES", small):
                if (t, k) not in gram_jobs:
                    extra_grams.setdefault(t, set()).add(k)
    for t in sorted(extra_grams, key=order.index):
        sz = sorted(extra_grams[t])
        jid = f"grams_{t}_{'-'.join(map(str, sz))}"
        J.append(_job(jid, "grams", [PY, HERE / "grams_job.py", t, "--sizes", ",".join(map(str, sz))], [], 6, "all"))
        for k in sz:
            gram_jobs[(t, k)] = jid

    def tests(n, name, what, deps, batch, inputs):
        jj = []
        B._test_jobs(jj, n, name, what, deps, ts[n], tchunk)
        for x in jj:
            x.update({"batch": batch, "n": str(n), "inputs": [str(i) for i in inputs] if x["kind"] == "test" else []})
            if x["kind"] == "report":
                x["outputs"] = [str(B.runs_dir(n) / name / "report.json")]
                x["inputs"] = []
        return jj

    for n in sorted(sets, key=lambda x: -int(x)):
        tasks = ts[n]
        for m in (RW_SMALL_METHODS if n in C.SMALL_SETS else RW_METHODS):   # t814: no WUDI at n = 8 / 14
            ref, beta = RW.ref_dir(n, m), RW.beta_file(n, m)
            sel = B.tuned_dir(n, m) / "selected.json"
            J.append(_job(f"rwref_{n}_{m}", "anchor",
                          [PY, HERE / "reforge_pp.py", "anchor", n, m, "--no-test", "--out", ref],
                          [select_job(n, m)], 5, n, gpu=False, inputs=[sel], outputs=[ref], method=m))
            J.append(_job(f"rwbeta_{n}_{m}", "measure",
                          [PY, HERE / "measure_pp.py", n, m, "--anchor-dir", ref, "--out-dir", beta.parent],
                          [f"rwref_{n}_{m}"], 5, n, inputs=[ref], outputs=[beta], method=m))
            core = [f"rwref_{n}_{m}", f"rwbeta_{n}_{m}"]
            data_deps, data_in = [prep_val], [ref, beta]
            if m == "lot":
                data_deps += [f"rwlotstats_{t}" for t in tasks]
                data_in += [RW.lot_stats_path(t) for t in tasks]

            def wudi_shards(labels, batch):
                ids = []
                if m != "wudi" or wshards <= 1:
                    return ids
                for lab in labels:
                    for i in range(wshards):
                        jid = f"rwwudi_{n}_{lab}_s{i}of{wshards}"
                        J.append(_job(jid, "reweight", [PY, HERE / "reweight_transfer.py", "wudikeys", n, lab, "--shard",
                                                        f"{i},{wshards}", *sg], core, batch, n, inputs=[ref, beta],
                                      method=m, shard=True))
                        ids.append(jid)
                return ids
            # batch 5: fixed-parameter screen
            fdir = RW.fixed_dir(n, m)
            arts = {v: RW.MJ.merged_path(n, f"rw_{m}", f"fixed_{v}") for v in RW_VARIANTS}
            sh = wudi_shards([f"fixed_{v}" for v in RW_VARIANTS], 5)
            J.append(_job(f"rwfix_{n}_{m}", "reweight", [PY, HERE / "reweight_transfer.py", "fixed", n, m],
                          core + data_deps + sh, 5, n, inputs=data_in, outputs=[fdir, *arts.values()], method=m))
            for v in RW_VARIANTS:
                tj = tests(n, RW.fixed_name(m, v), {"mdir": f"rw_{m}", "tag": f"fixed_{v}", "lambda": None,
                                                     "params": {"variant": v, "gamma": RW.FIXED_GAMMA, "reference": f"tuned_{m}"}},
                           [f"rwfix_{n}_{m}", prep_val], 5, [arts[v]])
                # the baseline variant's test is tuned_<m>/report.json: keep its report job in the closure of batch 5
                tj[-1]["deps"].append(f"report_{n}_tuned_{m}")
                J += tj
            # batch 6: independent HPO + finalize
            hpo_ids, hpo_out = [], []
            for g in RW.hpo_groups(m, small):
                deps = core + data_deps
                if m == "regmean":
                    k = int(g[len("examples"):])
                    deps = deps + sorted({gram_jobs[(t, k)] for t in tasks})
                if m == "wudi":
                    deps = deps + wudi_shards([f"hpo_{g}"], 6)
                gd = RW.hpo_dir(n, m, g)
                J.append(_job(f"rwhpo_{n}_{m}_{g}", "hpo",
                              [PY, HERE / "reweight_transfer.py", "hpo", n, m, "--group", g, *sg],
                              deps, 6, n, inputs=data_in, outputs=[gd], method=m))
                hpo_ids.append(f"rwhpo_{n}_{m}_{g}")
                hpo_out.append(gd)
            sels = {v: B.runs_dir(n) / RW.hpo_name(m, v) / "selected.json" for v in RW.MODES}
            J.append(_job(f"rwfin_{n}_{m}", "select", [PY, HERE / "reweight_transfer.py", "finalize", n, m, *sg],
                          hpo_ids, 6, n, gpu=False, inputs=hpo_out, outputs=list(sels.values()), method=m))
            for v in RW.MODES:
                J += tests(n, RW.hpo_name(m, v), {"selected": True}, [f"rwfin_{n}_{m}", prep_val], 6, [sels[v]])
    return J


# ------------------------------------------------------------------------------------------------ the DAG
def _final_select(n, m):
    return f"select_{n}_{m}_r2" if B.edge_file(n, m).exists() else f"select_{n}_{m}"


def full_plan(sets, tv_tasks="all"):
    """All jobs of every batch for `sets`: baselines (batch 1) + ReForge; each job has "batch", "n", "mem_gb"."""
    sets = [str(s) for s in sets]
    base = B.plan(sets, ("core", "defaults", "extra"), tv_tasks)
    for j in base:
        j["batch"] = 1
        j["n"] = _n_of(j)
        if j["kind"] == "report":                       # aggregate.py report <n> <name> -> RUNS/<n>/<name>/report.json
            j["outputs"] = [str(B.runs_dir(j["argv"][-2]) / j["argv"][-1] / "report.json")]
        if j["kind"] == "select":
            n_, m_ = j["argv"][-2], j["argv"][-1]
            if j["id"] == _final_select(n_, m_):
                j["outputs"] = [str(B.tuned_dir(n_, m_) / "selected.json")]
    rf = []
    for n in sorted(sets, key=lambda x: -int(x)):         # n = 100 first: longest chains start first
        if n in C.SMALL_SETS:                              # t814: n = 8 / 14 have no ReForge jobs (RegMean / LOT only)
            continue
        rf += reforge_jobs(n, lambda m, n=n: _final_select(n, m), None)
    rf += reweight_jobs(sets, base, _final_select)          # batches 5-6 (optional)
    jobs = base + rf
    for j in jobs:
        j["mem_gb"] = round(mem_gb(j), 1)
    return order(jobs)


def _n_of(j):
    """Set of a baseline job: ids are <kind>_<n>_...; the stores (prep, grams, fisher) are shared ("all")."""
    if j["kind"] in ("prep", "grams", "fisher"):
        return "all"
    n = j["id"].split("_")[1]
    assert n in C.ALL_SETS, j["id"]                                  # t814: + 8 / 14
    return n


def order(jobs):
    """Runner priority: stores / merges first, then the ReForge jobs (ready only once their anchors are), then the
    RegMean / ISO-CTS evaluations that lead to the anchors, then the other baseline evaluations."""
    def prio(j):
        k = j["kind"]
        if k in ("prep", "grams", "fisher", "merge", "tall", "lotstats"):
            return (0, 0)
        if k in ("anchor", "measure", "shuffle", "refine", "reweight", "hpo", "fxtest"):
            return (1, 0)
        crit = any(f"_{m}_" in j["id"] or j["id"].endswith(f"_{m}") or f"tuned_{m}_" in j["id"] for m in anchors())
        return (2 if crit else 3, {"val": 0, "select": 1, "test": 2, "report": 3}.get(k, 4))
    return sorted(jobs, key=prio)


def plan(batches, sets, tv_tasks="all"):
    """Jobs of the selected batches plus every (transitive) dependency, in runner priority order."""
    batches = {int(b) for b in batches}
    jobs = full_plan(sets, tv_tasks)
    by = {j["id"]: j for j in jobs}
    keep = {j["id"] for j in jobs if j["batch"] in batches}
    stack = list(keep)
    while stack:
        for d in by[stack.pop()]["deps"]:
            if d in by and d not in keep:
                keep.add(d)
                stack.append(d)
    return [j for j in jobs if j["id"] in keep]


# ------------------------------------------------------------------------------------------------ checks
NB_RE = re.compile(r"NBeta|_NB(_|$)")                                # the B/32 run names of NB / NBeta
RMPP_RE = re.compile(r"regmean_?pp|regmean\+\+|regmean_plus", re.I)


def _run_name(j):
    a = j["argv"]
    return Path(a[a.index("--out") + 1]).name if "--out" in a else ""


def check(jobs, full=None):
    """Static checks of a planned DAG -> list of problems (empty = ok)."""
    bad = []
    ids = {j["id"]: j for j in jobs}
    if len(ids) != len(jobs):
        bad.append("duplicate job ids")
    for j in jobs:
        for d in j["deps"]:
            if d not in ids:
                bad.append(f"{j['id']}: dependency {d} not planned")
        a = j["argv"]
        if "--inner" in a and a[a.index("--inner") + 1] == "nb":
            bad.append(f"{j['id']}: NB inner (NBeta / NB) is excluded")
        if NB_RE.search(j["id"]) or NB_RE.search(_run_name(j)):
            bad.append(f"{j['id']}: NBeta / NB run name")
        if RMPP_RE.search(j["id"]) or any(RMPP_RE.search(x) for x in a[1:3]):
            bad.append(f"{j['id']}: RegMean++")
        if j["kind"] == "refine":
            tr = a[a.index("--trials") + 1]
            want = "600" if _run_name(j).endswith("_bo600") else ("50" if ("_wide12x50" in _run_name(j) or "_w12x50" in _run_name(j)) else "200")
            if tr != want:
                bad.append(f"{j['id']}: --trials {tr}, expected {want} (MB_BO_TRIALS is for tests only)")
            if j["inner"] in ("anbr",) and "--nb-search-eta" not in a:
                bad.append(f"{j['id']}: ANB-R without --nb-search-eta")
        if "--small-grid" in a and not rw_small():
            bad.append(f"{j['id']}: --small-grid (MB_RW_SMALL_GRID is for tests only)")
    # acyclic (Kahn)
    indeg = {i: 0 for i in ids}
    for j in jobs:
        for d in j["deps"]:
            if d in ids:
                indeg[j["id"]] += 1
    users = {}
    for j in jobs:
        for d in j["deps"]:
            users.setdefault(d, []).append(j["id"])
    q = [i for i, v in indeg.items() if v == 0]
    seen = 0
    while q:
        i = q.pop()
        seen += 1
        for u in users.get(i, []):
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    if seen != len(ids):
        bad.append(f"dependency cycle among {len(ids) - seen} jobs")
    # every declared input is produced by a transitive dependency
    producer = {}
    for j in jobs:
        for o in j.get("outputs", []):
            producer.setdefault(o, j["id"])

    def closure(i):
        out, st = set(), [i]
        while st:
            for d in ids[st.pop()]["deps"]:
                if d in ids and d not in out:
                    out.add(d)
                    st.append(d)
        return out
    for j in jobs:
        if not j.get("inputs"):
            continue
        anc = closure(j["id"])
        for x in j["inputs"]:
            p = producer.get(x)
            if p is None:
                bad.append(f"{j['id']}: input {x} has no producing job")
            elif p not in anc:
                bad.append(f"{j['id']}: input {x} is produced by {p}, which is not a dependency")
    return bad


def counts(jobs):
    out = {}
    for j in jobs:
        out[j["kind"]] = out.get(j["kind"], 0) + 1
    return out


KINDS = ["prep", "grams", "fisher", "merge", "tall", "val", "select", "test", "report", "anchor", "measure", "shuffle",
         "refine", "lotstats", "reweight", "hpo"]
BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)   # local: + 8 (12 x 50 wide), 9 (8, gamma searched), 10 (7, gamma searched)


def print_plan(batches, sets, tv_tasks, do_check):
    full = full_plan(sets, tv_tasks)
    print(f"BACKBONE={C.BACKBONE} variant={C.VARIANT} WORK={C.WORK} RUNS={C.RUNS} trials={trials()}")
    print("jobs of each batch alone (without the dependencies from other batches), per set:")
    print(f"{'batch':>5} {'n':>4} " + " ".join(f"{k:>8}" for k in KINDS) + f" {'total':>7}")
    for b in BATCHES:
        for n in [str(s) for s in sets]:
            js = [j for j in full if j["batch"] == b and j["n"] == n]
            c = counts(js)
            print(f"{b:>5} {n:>4} " + " ".join(f"{c.get(k, 0):>8}" for k in KINDS) + f" {len(js):>7}")
    for b in BATCHES:
        shared = [j for j in full if j["n"] == "all" and j["batch"] == b]
        if shared:
            c = counts(shared)
            print(f"{b:>5} {'all':>4} " + " ".join(f"{c.get(k, 0):>8}" for k in KINDS) + f" {len(shared):>7}"
                  "   (shared by the sets: tv / val caches, Grams, Fisher; batch 5 LOT statistics)")
    sel = plan(batches, sets, tv_tasks)
    c = counts(sel)
    print(f"selected --batch {','.join(map(str, sorted(batches)))} (closed under dependencies): {len(sel)} jobs {c}")
    ref = [j for j in sel if j["kind"] == "refine"]
    print(f"  refine runs: {len(ref)} (" + ", ".join(f"{x} {sum(j['inner'] == x for j in ref)}"
                                                  for x in ("sum", "nsum", "bsum", "ident", "anbr", "nb")) + ")")
    if do_check:
        problems = check(sel) + check(full)
        print("CHECK", "OK" if not problems else f"FAILED ({len(problems)})")
        for p in problems[:50]:
            print("  ", p)
        return sel, problems
    return sel, []


# ------------------------------------------------------------------------------------------------ summary
def _read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def tailmean(x, k):
    return sum(sorted(x)[:k]) / k


def summarize_run(tasks, acc, expert, anchor=None):
    """fb/n100/task_audit fairness_metrics.summarize (subset): mean, bottom-20 % mean of acc / expert, #tasks below
    anchor - 1 pp, worst change vs the anchor."""
    T = len(tasks)
    k = int(math.ceil(0.2 * T))
    r = {"mean": sum(acc) / T}
    if expert is not None:
        ratios = [a / e for a, e in zip(acc, expert)]
        r["bottom20_acc_over_expert"] = tailmean(ratios, k)
        r["acc_over_expert_mean"] = sum(ratios) / T
    if anchor is not None:
        d = [a - b for a, b in zip(acc, anchor)]
        i = min(range(T), key=lambda i: d[i])
        r.update({"below_anchor_minus_1pp": sum(x < -1 for x in d), "worst_change_pp": d[i], "worst_task": tasks[i],
                  "mean_change_pp": sum(d) / T})
    return r


def summary(sets):
    import aggregate as AG
    ind = AG._individual()                                   # {fb name: (zero-shot test, final test)} 0..1
    rows, per_task = [], []
    for n in [str(s) for s in sets]:
        tasks = [C.fb_name(t) for t in C.task_sets()[n]]
        expert = [100 * ind[t][1] for t in tasks] if all(t in ind for t in tasks) else None
        anchors = {}
        for m in ANCHOR_METHODS:              # every anchor whose runs exist (MB_ANCHORS only plans)
            r = _read(B.tuned_dir(n, m) / "report.json")
            if r:
                anchors[m] = [100 * r[t]["accuracy"] for t in tasks]

        def add(kind, name, rep, anchor_m=None, extra=None):
            acc = [100 * rep[t]["accuracy"] for t in tasks]
            a = anchors.get(anchor_m) if anchor_m else None
            row = {"n": n, "kind": kind, "run": name, "anchor": anchor_m or "", **summarize_run(tasks, acc, expert, a)}
            row.update(extra or {})
            rows.append(row)
            for i, t in enumerate(tasks):
                per_task.append({"n": n, "run": name, "task": t, "acc": acc[i],
                                 "expert": expert[i] if expert else "", "anchor": a[i] if a else ""})
        for name in ["pretrained", "simple_average"] + [x for m in B.CORE + B.EXTRA for x in (m, f"tuned_{m}")]:
            r = _read(B.runs_dir(n) / name / "report.json")
            if r:
                add("baseline", name, r, None, {"params": json.dumps((r.get("selected") or r.get("default") or {}).get("params"))})
        rd = C.RUNS / n / "reforge"
        for d in sorted(rd.glob("*")) if rd.exists() else []:
            rep, res = _read(d / "report.json"), _read(d / "result.json")
            if not rep or d.name.startswith("anchor_"):
                continue
            m = next((x for x in ANCHOR_METHODS if d.name.startswith(x + "_")), None)
            extra = {}
            if res:
                extra = {"val_best": res.get("best", {}).get("val_mean"), "val_anchor": res.get("anchor_val_mean"),
                         "best_trial": res.get("best", {}).get("trial"), "n_complete": res.get("n_complete"),
                         "gpu": res.get("gpu")}
            add("reforge", d.name, rep, m, extra)
        rw_rows = reweight_summary(n, tasks, expert)
        for kind, name, rep, base_name, extra in rw_rows:
            add(kind, name, rep, None, extra)
            if base_name:                                    # deltas against the method's own baseline
                ref = _read(B.runs_dir(n) / base_name / "report.json")
                if ref:
                    rows[-1].update(summarize_run(tasks, [100 * rep[t]["accuracy"] for t in tasks], None,
                                                  [100 * ref[t]["accuracy"] for t in tasks]))
                    rows[-1]["anchor"] = base_name
    cols = ["n", "kind", "run", "anchor", "mean", "bottom20_acc_over_expert", "acc_over_expert_mean",
            "below_anchor_minus_1pp", "worst_change_pp", "worst_task", "mean_change_pp", "val_best", "val_anchor",
            "best_trial", "n_complete", "gpu", "params"]
    C.RUNS.mkdir(parents=True, exist_ok=True)
    with open(C.RUNS / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(C.RUNS / "per_task.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "run", "task", "acc", "expert", "anchor"])
        w.writeheader()
        w.writerows(per_task)
    fmt = lambda v, p=2: "—" if v is None or v == "" else (f"{v:.{p}f}" if isinstance(v, float) else str(v))  # noqa: E731
    L = [f"# Summary ({C.BACKBONE}, {C.VARIANT}), {time.strftime('%Y-%m-%d %H:%M')}", "",
         "Test accuracy (%), FusionBench taskpool semantics. bottom20 = mean of the lowest ceil(0.2 n) values of "
         "acc_t / expert_t (expert = the fine-tuned model's result.json final test); below -1 = #tasks with "
         "acc_t < anchor_t - 1 pp; worst = min_t (acc_t - anchor_t) [task]; anchor = the val-tuned RegMean / ISO-CTS "
         "baseline (tuned_<m>/report.json, bitwise the ReForge anchor).", ""]
    for n in [str(s) for s in sets]:
        L += [f"## n = {n}", "", "| run | anchor | mean | bottom20 acc/expert | below -1 | worst (pp) | val best | val anchor |",
              "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["n"] != n:
                continue
            worst = "—" if "worst_change_pp" not in r else f"{r['worst_change_pp']:.2f} ({r['worst_task']})"
            L.append(f"| {r['run']} | {r['anchor'] or '—'} | {fmt(r['mean'])} | {fmt(r.get('bottom20_acc_over_expert'), 4)} | "
                     f"{fmt(r.get('below_anchor_minus_1pp'))} | {worst} | {fmt(r.get('val_best'))} | {fmt(r.get('val_anchor'))} |")
        L.append("")
    (C.RUNS / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    try:
        AG.collect()                                         # WORK/RESULTS.md (baselines table)
    except Exception as e:  # noqa: BLE001
        print("aggregate.collect failed:", e)


def reweight_summary(n, tasks, expert):
    """Batches 5-6 rows of one n -> [(kind, run, report, own-baseline run, extra)], and RUNS/REWEIGHT_<n>.md in the B/32
    RESULTS.md layout (test mean / tail = mean of the lowest ceil(0.2 n) acc/expert in %, gains vs the method's own
    baseline: fixed screen vs tuned_<m>, HPO vs the HPO baseline variant)."""
    import reweight_transfer as RW
    out, L = [], []
    k = int(math.ceil(0.2 * len(tasks)))

    def accs(rep):
        return [100 * rep[t]["accuracy"] for t in tasks]

    def tail(a):
        return tailmean([x / e * 100 for x, e in zip(a, expert)], k) if expert else float("nan")
    for m in RW_METHODS:
        for kind, names in (("reweight_fixed", {"baseline": f"tuned_{m}", **{v: RW.fixed_name(m, v) for v in RW_VARIANTS}}),
                            ("reweight_hpo", {v: RW.hpo_name(m, v) for v in RW.MODES})):
            base_name = names["baseline"]
            base = _read(B.runs_dir(n) / base_name / "report.json")
            for v, name in names.items():
                rep = _read(B.runs_dir(n) / name / "report.json")
                if not rep:
                    continue
                if kind == "reweight_fixed":
                    res = _read(RW.fixed_dir(n, m) / v / "result.json") or {}
                    val = res.get("val_mean")
                else:
                    sel = _read(B.runs_dir(n) / name / "selected.json") or {}
                    val = sel.get("val_mean_valcache")
                extra = {"val_best": val, "params": json.dumps((_read(B.runs_dir(n) / name / "selected.json") or {}).get("params"))
                         if kind == "reweight_hpo" else json.dumps({"variant": v, "gamma": RW.FIXED_GAMMA})}
                if name != base_name or kind == "reweight_hpo":
                    out.append((kind, name, rep, base_name if name != base_name else None, extra))
                a = accs(rep)
                dm = dt = None
                if base:
                    b = accs(base)
                    dm, dt = sum(a) / len(a) - sum(b) / len(b), tail(a) - tail(b)
                L.append(f"| {kind[9:]} | {m} | {v} | {'—' if val is None else f'{val:.2f}'} | {sum(a) / len(a):.2f} / "
                         f"{tail(a):.2f} | " + ("—" if dm is None else f"{dm:+.2f} / {dt:+.2f}") + " |")
    if L:
        hdr = [f"# Reweighting transfer, n = {n} ({C.BACKBONE}, {C.VARIANT}), {time.strftime('%Y-%m-%d %H:%M')}", "",
               "fixed = batch 5 (reference's own val-selected hyper-parameters, gamma 0.5, no search; baseline = "
               "tuned_<m>); hpo = batch 6 (each variant tuned on val, ValCache; gains vs the HPO baseline). tail = mean "
               "of the lowest ceil(0.2 n) acc/expert (%). val = ValCache mean (%).", "",
               "| batch | method | variant | val | test mean / tail (%) | vs own baseline mean / tail (pp) |",
               "|---|---|---|---|---|---|"]
        C.RUNS.mkdir(parents=True, exist_ok=True)
        (C.RUNS / f"REWEIGHT_{n}.md").write_text("\n".join(hdr + L) + "\n")
    return out


# ------------------------------------------------------------------------------------------------ pack
PACK_SKIP = (".pt", ".safetensors", ".npy", ".npz", ".part", ".tmp")


def pack(out):
    """Every small result file: RUNS (json / md / csv / optuna.db), WORK/jobs/{done,logs}, val positions / manifest,
    Gram / Fisher / LOT position records, RESULTS.md; no weights, caches or task vectors."""
    out = Path(out)
    roots = [("runs", C.RUNS)] + [(str(x), C.WORK / x) for x in ("jobs/done", "jobs/logs", "valcache", "grams", "fisher",
                                                              "merged", "RESULTS.md", "tv/manifest.json", "lot_stats")]
    n = 0
    with tarfile.open(out, "w:gz") as tar:
        for arc, r in roots:
            if not r.exists():
                continue
            files = [r] if r.is_file() else sorted(p for p in r.rglob("*") if p.is_file())
            for p in files:
                if p.name.endswith(PACK_SKIP) or ".tmp" in p.name or "/_keys_" in str(p):
                    continue
                if arc in ("valcache", "merged") and p.suffix != ".json":
                    continue
                rel = Path(arc) if r.is_file() else Path(arc) / p.relative_to(r)
                tar.add(p, arcname=str(Path(C.VARIANT) / rel))
                n += 1
    print(f"packed {n} files -> {out} ({out.stat().st_size / 2**20:.1f} MiB)")


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["plan", "run", "status", "summary", "pack"])
    ap.add_argument("--batch", default="1", help="comma-separated batches (1, 2, 3, 4, 5, 6)")
    ap.add_argument("--sets", default="20,50,100")
    ap.add_argument("--tv-tasks", default="all", choices=["all", "sets", "store"])   # t814: store
    ap.add_argument("--only", default=None, help="regex on job ids (run / status / plan)")
    ap.add_argument("--write", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    batches = [int(b) for b in a.batch.split(",")]
    assert set(batches) <= set(BATCHES), batches
    sets = [s for s in a.sets.split(",")]
    assert set(sets) <= set(C.ALL_SETS), sets                          # t814: + 8 / 14
    pat = re.compile(a.only) if a.only else None

    def planner(filtered=True):
        js = plan(batches, sets, a.tv_tasks)
        return [j for j in js if pat.search(j["id"])] if (pat and filtered) else js
    if a.cmd == "plan":
        sel, problems = print_plan(batches, sets, a.tv_tasks, a.check)
        if a.write:
            Path(a.write).write_text("".join(json.dumps(j) + "\n" for j in planner()))
        sys.exit(1 if problems else 0)
    if a.cmd == "run":
        # the runner applies --only itself, so that a filtered runner keeps waiting while other runners (other --only
        # pools) work on its dependencies
        sys.exit(B.run(sets, None, a.max_hours, a.cpu_only, a.tv_tasks, a.only, a.retry_failed,
                       planner=lambda: planner(filtered=False)))
    if a.cmd == "status":
        B.status(sets, None, a.tv_tasks, planner=planner)
        return
    if a.cmd == "summary":
        summary(sets)
        return
    assert a.out, "pack needs --out F.tar.gz"
    pack(a.out)


if __name__ == "__main__":
    main()
