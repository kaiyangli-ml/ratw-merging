#!/usr/bin/env python3
"""Baseline stage of the B/32 scheme on any backbone (porting plan P2 + P7): grids, extension points, defaults, the job
DAG, and a small file-based job runner. Port of dataset100/fb/sweep.py GRIDS + gridext_jobs.json + submit_clean*.sh
(WUDI long points, FusionBench default rows, pretrained, simple average) and fb/phase3/baselines (grids.json).

Points of one (n, method) = the coarse grid (sweep.GRIDS, expand() order, src "grid") + the fixed extension points
(grids/gridext_jobs.json, verbatim copy, src = its tag "ext<i>") + the WUDI long points (src "it<N>": 1600, 3200, 6400 at
every n, + 12800 at n = 50 / 100; 25600 at 50 / 100 is gridext "ext0") [+ the pre-registered edge-rule points, src
"edge1", L/14 only, see EDGE_RULES]. Order (= the finalize tie-break): grid order, then the extension tags in sorted
string order (= the sorted sweep.points-<tag>.json file order of the B/32 finalize), each in file order, then "edge1".
Counts are asserted against EXPECTED_COUNTS (n=20: TA 13, TIES 71, ISO-C 6, ISO-CTS 27, WUDI 7, Fisher 4, RegMean 14;
n=50/100: 13, 79, 10, 42, 9, 5, 18); tests/test_baselines_cpu.py re-derives them from the reference files.

Extra baselines (P7): tsv_m, consensus_ta, consensus_ties, breadcrumbs, lot, ace_merging (added 2026-10-01) with the
grids of grids/extra_baselines_grids.json (verbatim copy of fb/phase3/baselines/grids.json); no extension, no edge rule.

Every point maps to a merged artifact WORK/merged/<n>/<mdir>/<tag>.safetensors and a scale lambda (merge_spec):
  task_arithmetic sum / sf;  ties_merging k<thr>_<mf> / sf;  iso_c default / sf;  iso_cts frac<csf> / sf;
  wudi it<N> / 1;  regmean n<k>_r<ratio> / 1;  fisher_merging n<k>_norm<T|F> (theta);  simple_average avg (theta);
  tsv_m tsv / alpha;  consensus_<base> k<prun_thre_k> / sf;  breadcrumbs keep<b>_rm<g> / sf;  lot lot / sf;
  ace_merging eps<eps>_k<k_frac> / sf (one merge job per eps writes every k_frac).

Results: RUNS/<n>/tuned_<method>/{points/<pid>.json, sweep.json, sweep.points-<tag>.json, selected.json,
test/c<i>.json, report.json}; default rows RUNS/<n>/<method>/report.json; pretrained, simple_average likewise
(RUNS = config.RUNS = $MB_RUNS, default WORK/runs; the same root reforge_pp.py / measure_pp.py / pipeline.py use).

  baselines_jobs.py points <n> <method>                 print the points (and their merged artifacts)
  baselines_jobs.py plan [--sets 20,50,100] [--groups core,defaults,extra] [--write F]   print / write the DAG (jsonl)
  baselines_jobs.py run  [--sets ...] [--groups ...] [--max-hours H] [--cpu-only] [--tv-tasks all|sets] [--only RE]
        claim-and-run loop (one process per GPU, e.g. CUDA_VISIBLE_DEVICES=i MB_RUNNER_ID=<host>-<i>; several hosts /
        Slurm jobs may share WORK on a shared filesystem): claims are atomic mkdirs under WORK/jobs/claims (heartbeat;
        stale after MB_CLAIM_STALE s, default 900; a restarted runner with the same MB_RUNNER_ID (default: the Slurm
        job id) and GPU reclaims its own claims at once), done markers WORK/jobs/done/<id> ("rc=<rc> ..."), logs
        WORK/jobs/logs/<id>.log. Exits 0 when every planned job is done, 3 when the deadline passed, 2 when only GPU
        jobs are left for a GPU-less runner, 1 when the rest is blocked by failed jobs (rerun with --retry-failed).
        Host-RAM gate (optional): with MB_HOST_MEM_GB=<GB> the runners of one host start a job only while the sum of
        the "mem_gb" estimates of the jobs running on this host (all runners, any WORK; registry in
        $MB_LOCAL_STATE, default /tmp/mb_runner_<uid>, guarded by a local flock) stays within it; a job always starts
        when nothing else runs on the host. Jobs without "mem_gb" count 0 (pipeline.py sets it for every job).
  baselines_jobs.py status [--sets ...] [--groups ...]  done / failed / claimed / waiting counts
The ReForge stages and the batch selection are in pipeline.py, which plans baselines + ReForge and uses this runner.
Environment: config.py (BACKBONE, MB_DATA, MB_WORK, MB_RUNS, ...), MB_VAL_CHUNK (points per val job, default 8),
MB_TEST_CHUNK (tasks per test job, default 10), MB_WUDI_SHARDS (key shards of the WUDI run, default 1), MB_EDGE_RULES
(all | regmean | none; default all), MB_MERGE_DEVICE (device of the CPU-faithful merges, default cpu), MB_CLAIM_STALE,
MB_RUNNER_ID, MB_HOST_MEM_GB, MB_LOCAL_STATE.
"""
import argparse
import contextlib
import fcntl
import hashlib
import itertools
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

PY = sys.executable

# ------------------------------------------------------------------------------------------------ grids (verbatim)
# dataset100/fb/sweep.py (2026-09-29), copied verbatim: LAMBDAS and GRIDS (method key -> (FusionBench method config,
# grid)). tests/test_baselines_cpu.py parses the reference file and asserts equality.
LAMBDAS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
GRIDS = {
    "task_arithmetic": ("task_arithmetic", {"scaling_factor": LAMBDAS}),
    "ties_merging": ("ties_merging", [
        {"merge_func": ["sum"], "threshold": [10, 20, 30], "scaling_factor": LAMBDAS},
        {"merge_func": ["mean"], "threshold": [10, 20, 30], "scaling_factor": [0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0]}]),
    "iso_c": ("isotropic_merging/iso_c", {"scaling_factor": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]}),
    "iso_cts": ("isotropic_merging/iso_cts", {"scaling_factor": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "common_space_fraction": [0.6, 0.7, 0.8, 0.9]}),
    "wudi": ("wudi/wudi", {"iter_num": [100, 200, 400, 800]}),
    "fisher_merging": ("fisher_merging/clip_fisher_merging", {"num_fisher_examples": [256, 512], "normalize_fisher_weight": [True, False]}),
    "regmean": ("regmean/clip_regmean", {"reduce_non_diagonal_ratio": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0], "num_regmean_examples": [256, 512]}),
}
GRIDEXT_FILE = HERE / "grids" / "gridext_jobs.json"                   # = dataset100/fb/gridext_jobs.json
EXTRA_GRIDS_FILE = HERE / "grids" / "extra_baselines_grids.json"     # = dataset100/fb/phase3/baselines/grids.json
# WUDI long-iteration points (submit_clean.sh / submit_clean2.sh): tag it<N>, one point {"iter_num": N} each
WUDI_LONG = {"20": [1600, 3200, 6400], "50": [1600, 3200, 6400, 12800], "100": [1600, 3200, 6400, 12800]}
CORE = ["task_arithmetic", "ties_merging", "iso_c", "iso_cts", "wudi", "fisher_merging", "regmean"]
EXTRA = ["tsv_m", "consensus_ta", "consensus_ties", "breadcrumbs", "lot", "ace_merging"]
SETS = ["20", "50", "100"]
EXPECTED_COUNTS = {
    "20": {"task_arithmetic": 13, "ties_merging": 71, "iso_c": 6, "iso_cts": 27, "wudi": 7, "fisher_merging": 4, "regmean": 14},
    "50": {"task_arithmetic": 13, "ties_merging": 79, "iso_c": 10, "iso_cts": 42, "wudi": 9, "fisher_merging": 5, "regmean": 18},
    "100": {"task_arithmetic": 13, "ties_merging": 79, "iso_c": 10, "iso_cts": 42, "wudi": 9, "fisher_merging": 5, "regmean": 18},
    # t814 (B/32 D2): small sets plan RegMean (+ LOT, EXTRA_COUNTS) only; no gridext entries -> the T=20 grid, 14 points
    "8": {"regmean": 14},
    "14": {"regmean": 14},
}
SMALL_SET_METHODS = ("regmean", "lot")        # t814: the only methods planned at config.SMALL_SETS (no default rows)
EXTRA_COUNTS = {"tsv_m": 15, "consensus_ta": 80, "consensus_ties": 80, "breadcrumbs": 117, "lot": 10, "ace_merging": 216}
# FusionBench default rows (submit_clean*.sh, fb.sbatch; values of fusion_bench_config/method/*.yaml where not overridden):
# test only, merged with the same code as the grid points. tsv_m / lot / ace_merging: grids.json "default".
DEFAULTS = {
    "simple_average": {},
    "task_arithmetic": {"scaling_factor": 0.3},
    "ties_merging": {"merge_func": "sum", "threshold": 20, "scaling_factor": 0.3},
    "iso_c": {"scaling_factor": 1.5},
    "iso_cts": {"scaling_factor": 1.5, "common_space_fraction": 0.8},
    "wudi": {"iter_num": 400},
    "fisher_merging": {"num_fisher_examples": 256, "normalize_fisher_weight": True},
    "regmean": {"reduce_non_diagonal_ratio": 0.95, "num_regmean_examples": 256},
}
WUDI_LR = 1e-5                      # fixed in fusion_bench.method.wudi.wudi_merging

# ------------------------------------------------------------------------------------------------ edge rules
# Grid-edge rules for ViT-L/14, written before any L/14 grid job (porting plan Q3/Q4; PORTING.md). Applied by
# aggregate.py select only when config.BACKBONE is in EDGE_RULE_BACKBONES (never in B/32 reproduction mode) and only to
# the CORE methods (the extra baselines' grids are pre-registered without extension). One round:
#   1. select over all points (grid + extension + long points) as usual;
#   2. for every parameter p with a rule: the "line" through the selected point = the evaluated points that agree with it
#      in every other parameter; if the selected value of p is the smallest ("low") or largest ("high") value on that
#      line and the rule has an entry for that side, the listed values of p are added at the selected values of the
#      other parameters (src "edge1"; points already evaluated are skipped);
#   3. after they are evaluated, select over all points again; that selection is final. If it still lies on an edge it
#      is reported in selected.json["edge"] ("still_on_edge"); no further points.
# Rule forms: ("values", {edge value: [new values]}) - only when the edge value is a listed key;
#             ("mult", [factors]) - new values = edge value * factor, rounded to 4 significant digits.
# Status: regmean (ratio lower edge 0.5 -> 0.0 ... 0.4 at the selected num_regmean_examples) is the pre-registered rule
# of PORTING.md. The other entries are the generic rule (MB_EDGE_RULES=regmean restricts to RegMean, =none disables).
# Sample-count parameters (num_regmean_examples, num_fisher_examples) and booleans have no rule: an edge there is
# reported only (data budget). Natural bounds have no rule (ratio 1.0, csf -> 1).
EDGE_RULE_BACKBONES = ("l14",)
EDGE_RULES = {
    "regmean": {"reduce_non_diagonal_ratio": {"low": ("values", {0.5: [0.0, 0.1, 0.2, 0.3, 0.4]}), "high": None}},
    "task_arithmetic": {"scaling_factor": {"low": ("mult", [0.3, 0.5, 0.7]), "high": ("mult", [1.3, 1.6, 2.0])}},
    "ties_merging": {"scaling_factor": {"low": ("mult", [0.3, 0.5, 0.7]), "high": ("mult", [1.3, 1.6, 2.0])},
                     "threshold": {"low": ("values", {5: [2, 3], 10: [5, 7]}), "high": ("values", {30: [40, 50], 80: [90]})}},
    "iso_c": {"scaling_factor": {"low": ("mult", [0.3, 0.5, 0.7]), "high": ("mult", [1.3, 1.6, 2.0])}},
    "iso_cts": {"scaling_factor": {"low": ("mult", [0.3, 0.5, 0.7]), "high": ("mult", [1.3, 1.6, 2.0])},
                "common_space_fraction": {"low": ("values", {0.6: [0.4, 0.5], 0.3: [0.1, 0.2]}),
                                          "high": ("values", {0.9: [0.95, 0.99], 0.95: [0.97, 0.99]})}},
    "wudi": {"iter_num": {"low": ("values", {100: [50]}), "high": ("values", {6400: [12800, 25600], 25600: [51200]})}},
    "fisher_merging": {},
}


def edge_rules_active(method):
    mode = os.environ.get("MB_EDGE_RULES", "all")
    if C.BACKBONE not in EDGE_RULE_BACKBONES or mode == "none" or method not in EDGE_RULES:
        return {}
    if mode == "regmean" and method != "regmean":
        return {}
    return EDGE_RULES[method]


def _r4(v):
    return float(f"{v:.4g}")


def edge_extension(method, points, results, best_params):
    """Pre-registered edge rule (EDGE_RULES): -> (detected [{param, side, value}], new points [params]).
    points: all evaluated params in order; results unused except for the evaluated set."""
    rules = edge_rules_active(method)
    detected, new = [], []
    seen = {canon(p) for p in points}
    for p, sides in rules.items():
        if p not in best_params:
            continue
        others = {k: v for k, v in best_params.items() if k != p}
        line = sorted({q[p] for q in points if p in q and all(_same(q.get(k), v) for k, v in others.items())})
        v = best_params[p]
        for side, at_edge in (("low", _same(v, line[0])), ("high", _same(v, line[-1]))):
            rule = (sides or {}).get(side)
            if not at_edge or len(line) < 2:
                continue
            detected.append({"param": p, "side": side, "value": v, "line": line, "rule": rule is not None})
            if rule is None:
                continue
            kind, spec = rule
            if kind == "values":
                key = next((k for k in spec if _same(k, v)), None)
                vals = spec[key] if key is not None else []
            else:
                vals = [_r4(v * f) for f in spec]
                if isinstance(v, int):
                    vals = [int(round(x)) for x in vals]
            for x in vals:
                q = dict(best_params, **{p: x})
                if canon(q) not in seen:
                    seen.add(canon(q))
                    new.append(q)
    return detected, new


def _same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))
    return a == b


# ------------------------------------------------------------------------------------------------ points
def expand(grid):
    """sweep.expand, verbatim: list of dicts in itertools.product order (list of sub-grids concatenated)."""
    out = []
    for g in (grid if isinstance(grid, list) else [grid]):
        keys = list(g)
        out += [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]
    return out


def canon(params):
    return json.dumps(params, sort_keys=True)


def fmt(v):
    """Number formatting of tags (`:g` for floats, as reforge_pp.merged_path), T/F for booleans."""
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, (int, str)):
        return str(v)
    return f"{float(v):g}"


def pid(params):
    """File-name id of a point."""
    return "__".join(f"{k}={fmt(v)}" for k, v in sorted(params.items())) or "default"


def gridext(n, method):
    return [j for j in json.loads(GRIDEXT_FILE.read_text()) if j["set"] == str(n) and j["key"] == method]


def extra_grids():
    return json.loads(EXTRA_GRIDS_FILE.read_text())


def grid_of(method):
    if method in GRIDS:
        return GRIDS[method][1]
    return extra_grids()[method]["grid"]


def runs_dir(n):
    return C.RUNS / str(n)


def tuned_dir(n, method):
    return runs_dir(n) / f"tuned_{method}"


def base_points(n, method):
    """[(params, src)] without the edge-rule points, in tie-break order; counts asserted."""
    n = str(n)
    out, seen = [], set()

    def add(ps, src):
        for p in ps:
            if canon(p) not in seen:
                seen.add(canon(p))
                out.append((p, src))
    add(expand(grid_of(method)), "grid")
    if method in CORE:
        tagged = {j["tag"]: j["points"] for j in gridext(n, method)}
        if method == "wudi":
            for it in WUDI_LONG[n]:
                assert f"it{it}" not in tagged
                tagged[f"it{it}"] = [{"iter_num": it}]
        for tag in sorted(tagged):
            add(tagged[tag], tag)
        want = EXPECTED_COUNTS[n][method]
    else:
        want = EXTRA_COUNTS[method]
    assert len(out) == want, f"{method} n={n}: {len(out)} points, expected {want} (grids / gridext_jobs.json changed?)"
    return out


def edge_file(n, method):
    return tuned_dir(n, method) / "edge.json"


def points(n, method):
    """[(params, src)] in tie-break order, including the edge-rule points if aggregate.select queued them."""
    out = base_points(n, method)
    f = edge_file(n, method)
    if f.exists():
        seen = {canon(p) for p, _ in out}
        out += [(p, "edge1") for p in json.loads(f.read_text())["points"] if canon(p) not in seen]
    return out


# ------------------------------------------------------------------------------------------------ point -> merge
def merge_spec(method, params):
    """-> (mdir, tag, lambda, group, group_params). lambda None = the artifact holds theta (no scaling).
    group: the merge job (one merge_job.py / extra_baselines.py run) producing the tag."""
    p = params
    if method == "task_arithmetic":
        return "task_arithmetic", "sum", p["scaling_factor"], "sum", {}
    if method == "ties_merging":
        thr, mf = p["threshold"], p["merge_func"]
        return "ties_merging", f"k{fmt(thr)}_{mf}", p["scaling_factor"], f"k{fmt(thr)}", {"threshold": thr, "merge_funcs": [mf]}
    if method == "iso_c":
        return "iso_c", "default", p["scaling_factor"], "default", {}
    if method == "iso_cts":
        csf = p["common_space_fraction"]
        return "iso_cts", f"frac{fmt(csf)}", p["scaling_factor"], f"frac{fmt(csf)}", {"frac": csf}
    if method == "wudi":
        return "wudi", f"it{p['iter_num']}", 1.0, "main", {"iters": [p["iter_num"]]}
    if method == "regmean":
        k, r = p["num_regmean_examples"], p["reduce_non_diagonal_ratio"]
        return "regmean", f"n{k}_r{fmt(r)}", 1.0, f"n{k}", {"num_examples": k, "ratios": [r]}
    if method == "fisher_merging":
        k, nf = p["num_fisher_examples"], p["normalize_fisher_weight"]
        return "fisher_merging", f"n{k}_norm{fmt(nf)}", None, f"n{k}", {"num_examples": k, "normalize": [nf]}
    if method == "simple_average":
        return "simple_average", "avg", None, "avg", {}
    if method == "tsv_m":
        return "tsv_m", "tsv", p["alpha"], "tsv", {}
    if method in ("consensus_ta", "consensus_ties"):
        return method, f"k{p['prun_thre_k']}", p["scaling_factor"], "all", {"ks": [p["prun_thre_k"]]}
    if method == "breadcrumbs":
        kb, kr = p["top_k_keep"], p["top_k_remove"]
        return "breadcrumbs", f"keep{fmt(kb)}_rm{fmt(kr)}", p["scaling_factor"], f"keep{fmt(kb)}_rm{fmt(kr)}", \
            {"top_k_keep": kb, "top_k_remove": kr}
    if method == "lot":
        return "lot", "lot", p["scaling_factor"], "lot", {}
    if method == "ace_merging":
        e, k = p["eps"], p["k_frac"]
        return "ace_merging", f"eps{fmt(e)}_k{fmt(k)}", p["scaling_factor"], f"eps{fmt(e)}", {"eps": e, "k_fracs": [k]}
    raise ValueError(method)


def _merge_list_params(acc, gp):
    for k, v in gp.items():
        if isinstance(v, list):
            acc.setdefault(k, [])
            acc[k] += [x for x in v if not any(_same(x, y) for y in acc[k])]
        else:
            acc[k] = v
    return acc


def default_params(method):
    if method in DEFAULTS:
        return DEFAULTS[method]
    d = extra_grids().get(method, {}).get("default")
    return d


# ------------------------------------------------------------------------------------------------ data-size needs
def sizes_needed(n_sets, key, tuned=True, default=True):
    """{task: sorted sizes} of RegMean Grams (key 'num_regmean_examples') / Fisher (key 'num_fisher_examples') needed
    by the tuned points (+ edge points) and / or the default row of the given sets."""
    method = "regmean" if key == "num_regmean_examples" else "fisher_merging"
    sets = C.task_sets()
    need = {}
    for n in n_sets:
        small = str(n) in C.SMALL_SETS                  # t814: small sets: tuned points of SMALL_SET_METHODS only
        if small and method not in SMALL_SET_METHODS:
            continue
        ks = ({p[key] for p, _ in points(n, method)} if tuned else set()) | ({DEFAULTS[method][key]} if default and not small else set())
        if not ks:
            continue
        for t in sets[n]:
            need.setdefault(t, set()).update(ks)
    return {t: sorted(v) for t, v in need.items()}


# ------------------------------------------------------------------------------------------------ the DAG
def _job(id_, kind, argv, deps=(), gpu=True, **kw):
    return {"id": id_, "kind": kind, "argv": [str(a) for a in argv], "deps": list(deps), "gpu": gpu, **kw}


def _h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def _chunks(xs, k):
    return [xs[i:i + k] for i in range(0, len(xs), k)]


GPU_MERGES = {"iso_c", "iso_cts", "wudi", "tsv_m", "breadcrumbs", "lot", "ace_merging"}       # the others run on the CPU (as in FusionBench)


def plan(sets=SETS, groups=("core", "defaults", "extra"), tv_tasks="all"):
    """The job DAG (list of dicts in priority order). Groups: core = the 7 FusionBench methods (grid + extension + long
    points, select, test); defaults = FusionBench default rows + pretrained + simple average (test only); extra = TSV-M,
    Consensus TA / TIES, Breadcrumbs, LOT, ACE-Merging (grid, select, test; TSV-M / LOT / ACE also their val-free
    default).
    Re-planned by the runner on every loop: an edge.json written by aggregate.py select adds the edge-rule merges /
    evaluations and a second selection (select_<n>_<m>_r2), on which the test jobs then depend."""
    sets = [str(s) for s in sets]
    ts = C.task_sets()
    vchunk = int(os.environ.get("MB_VAL_CHUNK", "8"))
    tchunk = int(os.environ.get("MB_TEST_CHUNK", "10"))
    wshards = int(os.environ.get("MB_WUDI_SHARDS", "1"))
    gpu_merge_dev = os.environ.get("MB_MERGE_DEVICE", "cpu") != "cpu"
    order = C.all_tasks()
    union = sorted({t for n in sets for t in ts[n]}, key=order.index)
    if tv_tasks == "store":                 # t814: the task list of the existing WORK/tv store (its prep job id)
        tv_list = json.loads((C.WORK / "tv" / "manifest.json").read_text())["tasks"]
        assert set(union) <= set(tv_list), "tv store lacks tasks of the selected sets"
    else:
        tv_list = order if tv_tasks == "all" else union
    jobs = []
    prep_tv = f"prep_tv_{_h(','.join(tv_list))}"
    prep_val = f"prep_val_{_h(','.join(union))}"
    jobs.append(_job(prep_tv, "prep", [PY, HERE / "build_tv_store.py", "--once", "--tasks", ",".join(tv_list)], gpu=False))
    jobs.append(_job(prep_val, "prep", [PY, HERE / "build_caches.py", "--no-check", "--tasks", ",".join(union)]))
    methods = (CORE if "core" in groups else []) + (EXTRA if "extra" in groups else [])
    dmethods = ((list(DEFAULTS) if "defaults" in groups else []) + (["tsv_m", "lot", "ace_merging"] if "extra" in groups else []))
    store_jobs = {}
    if {"regmean", "fisher_merging"} & set(methods + dmethods):
        for key, kind, script in (("num_regmean_examples", "grams", "grams_job.py"),
                                  ("num_fisher_examples", "fisher", "fisher_job.py")):
            m_ = "regmean" if kind == "grams" else "fisher_merging"
            for t, sz in sizes_needed(sets, key, m_ in methods, m_ in dmethods).items():
                jid = f"{kind}_{t}_{'-'.join(map(str, sz))}"
                store_jobs[(kind, t)] = jid
                jobs.append(_job(jid, kind, [PY, HERE / script, t, "--sizes", ",".join(map(str, sz))]))
    methods_all, dmethods_all = methods, dmethods
    for n in sets:
        tasks = ts[n]
        if n in C.SMALL_SETS:               # t814: RegMean / LOT sweep only; no default rows, no pretrained test
            methods = [m for m in methods_all if m in SMALL_SET_METHODS]
            dmethods = []
        else:
            methods, dmethods = methods_all, dmethods_all
        entries = [(m, p, src) for m in methods for p, src in points(n, m)]
        entries += [(m, default_params(m), "default") for m in dmethods]
        # merge groups: base (grid / extension / default) first, then edge points that need a new artifact
        mg, tag_group = {}, {}
        for edge in (False, True):
            for m, p, src in entries:
                if (src == "edge1") != edge:
                    continue
                mdir, tag, lam, g, gp = merge_spec(m, p)
                if m == "wudi":
                    g = "main"
                if (mdir, tag) in tag_group:
                    continue
                if edge:
                    g = f"{g}_edge1"
                prev = mg.get((mdir, g), (m, {}))[1]
                mg[(mdir, g)] = (m, _merge_list_params(dict(prev), gp))
                tag_group[(mdir, tag)] = g
        merge_ids = {}
        for (mdir, g), (m, gp) in sorted(mg.items(), key=lambda kv: (kv[0][0] != "wudi", kv[0])):
            base = f"merge_{n}_{mdir}_{g}"
            deps = [prep_tv]
            if m == "regmean":
                deps += [store_jobs[("grams", t)] for t in tasks]
            if m == "fisher_merging":
                deps += [store_jobs[("fisher", t)] for t in tasks]
            if m in ("consensus_ta", "consensus_ties"):
                deps += [f"tall_{n}_{m}", prep_val]
                gp = {"ks": sorted(gp["ks"])}
            if m == "wudi":
                gp = {"iters": sorted(gp["iters"]), "run": g}
            if m == "ace_merging":
                gp = {"eps": gp["eps"], "k_fracs": sorted(gp["k_fracs"])}
            script = HERE / ("extra_baselines.py" if m in EXTRA else "merge_job.py")
            gpu = m in GPU_MERGES or gpu_merge_dev
            if m == "wudi" and wshards > 1:
                ids = []
                for i in range(wshards):
                    jid = f"{base}_s{i}of{wshards}"
                    jobs.append(_job(jid, "merge", [PY, script, n, m, json.dumps({**gp, "shard": [i, wshards]})], deps, gpu=gpu))
                    ids.append(jid)
                jid = f"{base}_assemble"
                jobs.append(_job(jid, "merge", [PY, script, n, m, json.dumps({**gp, "assemble": True})], ids, gpu=False))
                merge_ids[(mdir, g)] = jid
            else:
                jobs.append(_job(base, "merge", [PY, script, n, m, json.dumps(gp)], deps, gpu=gpu))
                merge_ids[(mdir, g)] = base
        for m in ("consensus_ta", "consensus_ties"):
            if m in methods:
                jobs.append(_job(f"tall_{n}_{m}", "tall", [PY, HERE / "extra_baselines.py", n, f"tall_{m}", "{}"],
                                 [prep_tv, prep_val]))
        # val evaluations of the tuned points: grouped by merged artifact (base and edge points apart), chunked
        for m in methods:
            by = {}
            for mm, p, src in entries:
                if mm != m or src == "default":
                    continue
                mdir, tag, lam, _, _ = merge_spec(m, p)
                by.setdefault((mdir, tag, src == "edge1"), []).append({"params": p, "lambda": lam, "src": src})
            base_ids, edge_ids = [], []
            for (mdir, tag, edge), pts in by.items():
                for ch in _chunks(pts, vchunk):
                    jid = f"val_{n}_{m}_{tag}_{_h(json.dumps(ch, sort_keys=True))}"
                    spec = {"split": "val", "n": n, "method": m, "mdir": mdir, "tag": tag, "points": ch}
                    jobs.append(_job(jid, "val", [PY, HERE / "eval_job.py", json.dumps(spec)],
                                     [merge_ids[(mdir, tag_group[(mdir, tag)])], prep_val]))
                    (edge_ids if edge else base_ids).append(jid)
            sel = f"select_{n}_{m}"
            jobs.append(_job(sel, "select", [PY, HERE / "aggregate.py", "select", n, m], base_ids, gpu=False))
            if edge_file(n, m).exists():
                jobs.append(_job(f"{sel}_r2", "select", [PY, HERE / "aggregate.py", "select", n, m],
                                 [sel] + base_ids + edge_ids, gpu=False))
                sel = f"{sel}_r2"
            _test_jobs(jobs, n, f"tuned_{m}", {"selected": True}, [sel, prep_val], tasks, tchunk)
        # default rows (FusionBench defaults; TSV-M / LOT val-free defaults), pretrained
        for m in dmethods:
            p = default_params(m)
            mdir, tag, lam, _, _ = merge_spec(m, p)
            _test_jobs(jobs, n, m, {"mdir": mdir, "tag": tag, "lambda": lam, "params": p, "default": True},
                       [merge_ids[(mdir, tag_group[(mdir, tag)])], prep_val], tasks, tchunk)
        if "defaults" in groups and n not in C.SMALL_SETS:
            _test_jobs(jobs, n, "pretrained", {"mdir": None, "tag": None, "lambda": None, "params": {}, "default": True},
                       [prep_tv, prep_val], tasks, tchunk)
    seen, out = set(), []
    for j in jobs:                                         # first definition of an id wins (shared store jobs)
        if j["id"] not in seen:
            seen.add(j["id"])
            out.append(j)
    # priority (= the order in which a runner looks for a ready job): the long WUDI runs right after the stores
    prio = lambda j: {"prep": 0, "grams": 2, "fisher": 2, "tall": 3, "merge": 3, "val": 4, "select": 5, "test": 6,   # noqa: E731
                      "report": 7}[j["kind"]] - (2 if j["kind"] == "merge" and "_wudi_" in j["id"] else 0)
    return sorted(out, key=prio)


def _test_jobs(jobs, n, name, what, deps, tasks, tchunk):
    ids = []
    for ci, ch in enumerate(_chunks(tasks, tchunk)):
        jid = f"test_{n}_{name}_c{ci}"
        spec = {"split": "test", "n": n, "name": name, "tasks": ch, "chunk": ci, **what}
        jobs.append(_job(jid, "test", [PY, HERE / "eval_job.py", json.dumps(spec)], deps))
        ids.append(jid)
    jobs.append(_job(f"report_{n}_{name}", "report", [PY, HERE / "aggregate.py", "report", n, name], ids, gpu=False))


# ------------------------------------------------------------------------------------------------ runner
JOBS = lambda: C.WORK / "jobs"                                            # noqa: E731


def _owner():
    return {"host": socket.gethostname(), "pid": os.getpid(), "slurm": os.environ.get("SLURM_JOB_ID"),
            "runner": os.environ.get("MB_RUNNER_ID") or os.environ.get("SLURM_JOB_ID"),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}


_DONE_OK = {}                                # done markers with rc=0 are final: read once per process (NFS)


def done_state():
    d = JOBS() / "done"
    out = {}
    if d.exists():
        for f in d.iterdir():
            if f.name.startswith(".") or ".tmp" in f.name:
                continue
            v = _DONE_OK.get(f.name)
            if v is None:
                try:
                    v = f.read_text().strip()
                except FileNotFoundError:            # removed by --retry-failed meanwhile
                    continue
                if v.startswith("rc=0"):
                    _DONE_OK[f.name] = v
            out[f.name] = v
    return out


def _claim(jid, stale):
    c = JOBS() / "claims" / jid
    c.parent.mkdir(parents=True, exist_ok=True)
    try:
        c.mkdir()
    except FileExistsError:
        try:
            own = json.loads((c / "owner.json").read_text())
            hb = (c / "heartbeat").stat().st_mtime
        except (OSError, ValueError):
            own, hb = {}, c.stat().st_mtime
        me = _owner()
        mine = own.get("runner") and own.get("runner") == me["runner"] and own.get("gpu") == me["gpu"]
        if not mine and time.time() - hb < stale:
            return False
        print(f"[runner] taking over claim {jid} from {own} (heartbeat {time.time() - hb:.0f}s old)", flush=True)
    (c / "owner.json").write_text(json.dumps(_owner()))
    (c / "heartbeat").write_text(str(time.time()))
    return True


def _claim_active(jid, stale):
    c = JOBS() / "claims" / jid
    if not c.exists():
        return False
    try:
        return time.time() - (c / "heartbeat").stat().st_mtime < stale
    except OSError:
        return time.time() - c.stat().st_mtime < stale


# ---- host-RAM gate (MB_HOST_MEM_GB): a registry of the jobs running on this host, on local disk
def _local_state():
    d = Path(os.environ.get("MB_LOCAL_STATE") or f"/tmp/mb_runner_{os.getuid()}")
    (d / "running").mkdir(parents=True, exist_ok=True)
    return d


@contextlib.contextmanager
def _host_lock():
    with open(_local_state() / "lock", "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _host_mem_in_use():
    """Sum of mem_gb of the jobs registered by live runner processes of this host (dead entries are removed)."""
    tot = 0.0
    for f in (_local_state() / "running").glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not _alive(int(r["pid"])):
            f.unlink(missing_ok=True)
            continue
        tot += float(r.get("mem_gb") or 0)
    return tot


def _register(j):
    f = _local_state() / "running" / f"{os.getpid()}.json"
    f.write_text(json.dumps({"pid": os.getpid(), "job": j["id"], "mem_gb": j.get("mem_gb", 0), "work": str(C.WORK)}))
    return f


def _claim_next(cands, stale):
    """Claim the first candidate (priority order) that fits the host-RAM budget; -> job or None."""
    budget = os.environ.get("MB_HOST_MEM_GB")
    if not budget:
        return next((j for j in cands if _claim(j["id"], stale)), None)
    with _host_lock():
        used = _host_mem_in_use()
        for j in cands:
            need = float(j.get("mem_gb") or 0)
            if used > 0 and used + need > float(budget):
                continue
            if _claim(j["id"], stale):
                _register(j)
                return j
    return None


def _run_job(j):
    logs = JOBS() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    hb = JOBS() / "claims" / j["id"] / "heartbeat"
    stop = threading.Event()

    def beat():
        while not stop.wait(60):
            try:
                hb.write_text(str(time.time()))
            except OSError:
                pass
    th = threading.Thread(target=beat, daemon=True)
    th.start()
    t0 = time.time()
    with open(logs / f"{j['id']}.log", "a") as f:
        f.write(f"\n### {time.strftime('%Y-%m-%dT%H:%M:%S')} {json.dumps(_owner())}\n### {' '.join(j['argv'])}\n")
        f.flush()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        rc = subprocess.run(j["argv"], stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE), env=env).returncode
    stop.set()
    secs = int(time.time() - t0)
    d = JOBS() / "done"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{j['id']}.tmp{os.getpid()}"            # atomic: other runners never read a half-written marker
    tmp.write_text(f"rc={rc} {socket.gethostname()} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} {secs}s\n")
    os.replace(tmp, d / j["id"])
    return rc, secs


def _has_gpu():
    if C.DEVICE == "cpu":                     # MB_DEVICE=cpu (tests): "GPU" jobs run on the CPU
        return True
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def run(sets, groups, max_hours=None, cpu_only=False, tv_tasks="all", only=None, retry_failed=False, planner=None):
    """Claim-and-run loop over planner() (default: this file's plan(sets, groups, tv_tasks)); pipeline.py passes its
    own planner (baselines + ReForge)."""
    planner = planner or (lambda: plan(sets, groups, tv_tasks))
    stale = float(os.environ.get("MB_CLAIM_STALE", "900"))
    deadline = time.time() + 3600 * max_hours if max_hours else None
    gpu_ok = (not cpu_only) and _has_gpu()
    pat = re.compile(only) if only else None
    print(f"[runner] {json.dumps(_owner())} sets={sets} groups={groups} gpu={gpu_ok} work={C.WORK}", flush=True)
    if retry_failed:
        for k, v in done_state().items():
            if not v.startswith("rc=0"):
                (JOBS() / "done" / k).unlink(missing_ok=True)      # several runners may start with --retry-failed
    while True:
        done = done_state()                    # before plan(): a finished select's edge.json is then visible to plan()
        all_jobs = planner()
        jobs = [j for j in all_jobs if pat.search(j["id"])] if pat else all_jobs
        ids = {j["id"] for j in jobs}
        ok = {k for k, v in done.items() if v.startswith("rc=0")}
        failed = {k for k, v in done.items() if not v.startswith("rc=0")}
        todo = [j for j in jobs if j["id"] not in done]
        if not todo:
            print(f"[runner] all {len(jobs)} jobs done", flush=True)
            return 0
        if deadline and time.time() > deadline:
            print("[runner] deadline reached", flush=True)
            return 3
        ready = [j for j in todo if all(d in ok for d in j["deps"])]
        gpu_only = gpu_ok and os.environ.get("MB_GPU_ONLY") == "1"   # local: GPU runners leave CPU jobs to --cpu-only runners
        mine = [j for j in ready if j["gpu"]] if gpu_only else [j for j in ready if gpu_ok or not j["gpu"]]
        got = _claim_next(mine, stale)
        if got is not None:
            print(f"[runner] START {got['id']}" + (f" (mem_gb {got['mem_gb']})" if got.get("mem_gb") else ""), flush=True)
            try:
                rc, secs = _run_job(got)
            finally:
                if os.environ.get("MB_HOST_MEM_GB"):
                    (_local_state() / "running" / f"{os.getpid()}.json").unlink(missing_ok=True)
            print(f"[runner] END {got['id']} rc={rc} {secs}s", flush=True)
            continue
        if any(_claim_active(j["id"], stale) for j in all_jobs if j["id"] not in done):
            time.sleep(20)                     # others (any --only pool) are running jobs that may unblock more
            continue
        if mine and os.environ.get("MB_HOST_MEM_GB") and _host_mem_in_use() > 0:
            time.sleep(20)                     # ready jobs wait for host RAM held by jobs of another WORK
            continue
        if gpu_only and ready:
            time.sleep(20)                     # local: only CPU jobs are ready; the --cpu-only runners take them
            continue
        if ready and not mine:
            print(f"[runner] only GPU jobs are ready ({len(ready)}) and this runner has no GPU", flush=True)
            return 2
        unknown = sorted({d for j in todo for d in j["deps"] if d not in ids and d not in ok})
        print(f"[runner] nothing can run: failed {sorted(failed)[:20]}; dependencies outside the plan {unknown[:10]}",
              flush=True)
        return 1


def status(sets, groups, tv_tasks="all", planner=None):
    jobs = planner() if planner else plan(sets, groups, tv_tasks)
    done = done_state()
    stale = float(os.environ.get("MB_CLAIM_STALE", "900"))
    rows = {}
    for j in jobs:
        s = ("ok" if done[j["id"]].startswith("rc=0") else "FAILED") if j["id"] in done else \
            ("running" if _claim_active(j["id"], stale) else "waiting")
        rows.setdefault(j["kind"], {}).setdefault(s, 0)
        rows[j["kind"]][s] += 1
    for k, v in rows.items():
        print(f"{k:8s} {v}")
    bad = [j["id"] for j in jobs if j["id"] in done and not done[j["id"]].startswith("rc=0")]
    if bad:
        print("failed:", bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["points", "plan", "run", "status"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--sets", default="20,50,100")
    ap.add_argument("--groups", default="core,defaults,extra")
    ap.add_argument("--write", default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--tv-tasks", default="all", choices=["all", "sets", "store"])
    ap.add_argument("--only", default=None, help="regex on job ids")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    sets, groups = a.sets.split(","), a.groups.split(",")
    if a.cmd == "points":
        n, m = a.args
        for p, src in points(n, m):
            mdir, tag, lam, g, _ = merge_spec(m, p)
            print(f"{src:8s} {canon(p):80s} -> merged/{n}/{mdir}/{tag} lambda={lam}")
        print(len(points(n, m)), "points")
    elif a.cmd == "plan":
        js = plan(sets, groups, a.tv_tasks)
        if a.write:
            Path(a.write).write_text("".join(json.dumps(j) + "\n" for j in js))
        kinds = {}
        for j in js:
            kinds[j["kind"]] = kinds.get(j["kind"], 0) + 1
        print(len(js), "jobs", kinds)
    elif a.cmd == "run":
        sys.exit(run(sets, groups, a.max_hours, a.cpu_only, a.tv_tasks, a.only, a.retry_failed))
    else:
        status(sets, groups, a.tv_tasks)


if __name__ == "__main__":
    main()
