#!/usr/bin/env python3
"""Cross-method reweighting transfer (batches 5 and 6 of pipeline.py): the ReForge++ task weights applied to the
aggregation objective of the native reconstruction methods RegMean, LOT and WUDI.

Port of the original ViT-B/32 experiment dataset100/fb/phase3/reweight_transfer_20261003 (PROTOCOL.md, algorithms.py,
run.py, summarize.py, test_parity.py; independent_hpo/{PROTOCOL.md, tune.py, finalize.py}; the same code ran the
task20_extension / task8_14_extension), on top of THIS package's native merges: merge_job.regmean_key (FusionBench
merging_with_regmean_weights, Grams from grams_job.py), extra_baselines.lot_features / lot_task_grams (= lot_tau's
hooks and summands), merge_job.wudi_key (FusionBench wudi_merging's loop, now with optional per-task loss weights).
With all weights 1 every builder reproduces the native merge (tests/test_reweight_cpu.py, bitwise on the CPU).

Protocol (per native method m in {regmean, lot, wudi} and task set n):
  reference C  = m's own val-selected deployed model, bitwise the tuned_<m> model (reforge_pp.py anchor <n> <m>
                 --no-test --out RUNS/<n>/reweight/ref_<m>; its test = RUNS/<n>/tuned_<m>/report.json)
  beta         = measure_pp.py at C on the ValCache val subsets: beta_t = max(k_t, 1) / n_t, k_t = #images the expert
                 gets right and C gets wrong (RUNS/reweight_beta/<n>_<m>.json); pi = beta^gamma / mean(beta^gamma)
  d_t          = m's native per-task loss at C, per module (parameter key):
                   RegMean  (C - theta_t) G~_t (C - theta_t)^T summed, G~_t = reduce_non_diagonal_elements(G_t, ratio)
                   LOT      (C - tau_t) G_t (C - tau_t)^T (linear; G_t = X_t^T X_t) / sum (C - tau_t)^2 G_t (LayerNorm),
                            C = the deployed reference task vector (C_theta - theta_0, LOT scale included)
                   WUDI     sum ((C - tau_t) tau_t^T)^2 / ||tau_t||^2
  weights q    = task_weights(variant): baseline 1; beta pi; error (1/d)/mean; both (pi/d)/mean (always mean 1);
                 error/both: any d_t <= 1e-12 in a module -> the whole module stays at C (fallback, recorded)
  re-merge     with q in the aggregation objective, keeping m's per-task loss, solver, initialisation, iteration budget
               and deployment scale:
                   RegMean  each task's Gram term G_t -> q_t G_t, then merging_with_regmean_weights (CPU, as native)
                   LOT      T* = pinv(sum q_t G_t) sum q_t G_t tau_t^T (linear) / Hadamard quotient (LayerNorm)
                   WUDI     Adam (lr 1e-5) from sum_t tau_t on sum_t q_t ||(U - tau_t) tau_t^T||^2 / ||tau_t||^2
               Keys a method does not reweight (biases, embeddings, other LayerNorms, non-2-D WUDI keys) stay at C, which
               equals the native value there. The deployed model is theta_0 + lambda * tau (lambda = C's own: LOT its
               scaling factor, RegMean / WUDI 1); a fallback module is exactly C's module (LOT: not theta_0 + lambda * C,
               i.e. no double scaling).

batch 5 (fixed-parameter screen; B/32 run.py): C's own hyper-parameters, gamma 0.5, no new search; variants beta /
  error / both are built, val-scored (ValCache) and tested; baseline = C (val-scored; test = tuned_<m>/report.json).
batch 6 (independent HPO; B/32 independent_hpo/tune.py + finalize.py): each variant re-tuned on val (ValCache mean)
  over the declared grids, the reference C and beta kept fixed (d is recomputed with each candidate's own statistics):
    RegMean  num_regmean_examples {128, 256, 512, 1024} (one job per value) x reduce_non_diagonal_ratio
             {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0}
    LOT      scaling_factor {0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0} (64 exemplars, seed 0, fixed)
    WUDI     iter_num {100, ..., 12800} (doubling) saved along ONE Adam trajectory per (variant, gamma) job
    beta / both additionally gamma {0.25, 0.5, 1, 2}; baseline / error gamma 0.
  Within a job the first maximum in the B/32 candidate order wins (mode, gamma, ratio | scale | iter); across jobs
  (finalize) the highest val, ties to the lexically first job (group) name. Only the val-best of each variant is tested.

Outputs (RUNS = config.RUNS, WORK = config.WORK):
  WORK/lot_stats/<task>.safetensors + .json         per-task LOT statistics G_t (shared by every n; positions recorded)
  RUNS/<n>/reweight/ref_<m>/{anchor.pt, meta.json}  reference C;  RUNS/reweight_beta/<n>_<m>.json  beta at C
  RUNS/<n>/reweight/fixed_<m>/{provenance.json, <variant>/{result.json, weights.json}, DONE.json}
  WORK/merged/<n>/rw_<m>/fixed_<variant>.safetensors (kind theta = the deployed model) -> RUNS/<n>/rwfix_<m>_<variant>/
  RUNS/<n>/reweight/hpo_<m>/<group>/{provenance.json, trials.json, best_<variant>.json, DONE.json};
  WORK/merged/<n>/rwhpo_<m>/<group>__best_<variant>.safetensors (theta); finalize -> RUNS/<n>/reweight/hpo_<m>/final/
  validation_selection.json and RUNS/<n>/rwhpo_<m>_<variant>/selected.json -> test chunks -> report.json
  WORK/reweight/wudi/<n>/<label>/<key>.safetensors  per-key WUDI results (resumable / shardable; removed after the job
  unless MB_RW_KEEP_KEYS=1)

Usage:
  reweight_transfer.py lotstats <task>
  reweight_transfer.py wudikeys <n> <label> [--shard i,k] [--small-grid]   label fixed_<variant> | hpo_<variant>_g<gamma>
  reweight_transfer.py fixed <n> regmean|lot|wudi
  reweight_transfer.py hpo <n> regmean|lot|wudi --group G [--small-grid]
  reweight_transfer.py finalize <n> regmean|lot|wudi [--small-grid]
--small-grid (tests only; pipeline.check rejects it): tiny grids / iteration budgets for the CPU toy run.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import merge_job as MJ  # noqa: E402

MODES = tuple(v for v in ("baseline", "beta", "error", "both")      # local 2026-10-08: MB_RW_MODES subset
              if v in os.environ.get("MB_RW_MODES", "baseline,beta,error,both").split(","))
assert "baseline" in MODES, MODES
METHODS = ("regmean", "lot", "wudi")
FIXED_GAMMA = 0.5
FALLBACK_D = 1e-12
# independent HPO grids (B/32 independent_hpo/tune.py, verbatim)
GRIDS = {"GAMMAS": (0.25, 0.5, 1.0, 2.0),
         "ITERS": (100, 200, 400, 800, 1600, 3200, 6400, 12800),
         "SCALES": (0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0),
         "RATIOS": (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
         "EXAMPLES": (128, 256, 512, 1024)}
SMALL_GRIDS = {"GAMMAS": (0.5, 2.0), "ITERS": (3, 6), "SCALES": (0.7, 1.0), "RATIOS": (0.5, 1.0), "EXAMPLES": (128, 256)}
LOT_NUM, LOT_SEED = 64, 0                  # extra_baselines.LOT_NUM / LOT_SEED (grids.json lot "fixed")


def grid(name, small=False):
    return (SMALL_GRIDS if small else GRIDS)[name]


def gname(g):
    return f"{g:g}"


def hpo_groups(m, small=False):
    """Job (group) names of one (n, method) HPO, as B/32 independent_hpo/manifest.json."""
    if m == "regmean":
        return [f"examples{k}" for k in grid("EXAMPLES", small)]
    if m == "lot":
        return ["all"]
    out = []
    for mode in MODES:
        for g in (grid("GAMMAS", small) if mode in ("beta", "both") else (0.0,)):
            out.append(f"{mode}_g{gname(g)}")
    return out


# ------------------------------------------------------------------------------------------------ paths
def ref_dir(n, m):
    return C.RUNS / str(n) / "reweight" / f"ref_{m}"


def beta_file(n, m):
    return C.RUNS / "reweight_beta" / f"{n}_{m}.json"


def fixed_dir(n, m):
    return C.RUNS / str(n) / "reweight" / f"fixed_{m}"


def hpo_dir(n, m, group=None):
    d = C.RUNS / str(n) / "reweight" / f"hpo_{m}"
    return d / group if group else d


def lot_stats_path(task):
    return C.WORK / "lot_stats" / f"{C.data_name(task)}.safetensors"


def wudi_keys_dir(n, label):
    return C.WORK / "reweight" / "wudi" / str(n) / label


def fixed_name(m, mode):
    """RUNS/<n>/<name>/ of a batch-5 test report."""
    return f"rwfix_{m}_{mode}"


def hpo_name(m, mode):
    return f"rwhpo_{m}_{mode}"


# ------------------------------------------------------------------------------------------------ B/32 algorithms.py
def task_weights(mode, pi, d0=None):
    """algorithms.task_weights, verbatim: -> (q normalised to mean 1, fallback)."""
    assert mode in MODES
    p = torch.as_tensor(pi)
    assert bool(torch.all(torch.isfinite(p) & (p > 0)))
    w = p.clone() if mode in ("beta", "both") else torch.ones_like(p)
    fallback = False
    if mode in ("error", "both"):
        assert d0 is not None and bool(torch.all(torch.isfinite(d0)))
        fallback = bool(torch.any(d0 <= FALLBACK_D))
        if not fallback:
            w = w / d0
    return w / w.mean(), fallback


def drift(C_, V, G):
    """algorithms.drift, verbatim: sum((C - V) G (C - V)^T) (G 2-D) or sum((C - V)^2 G) (G 1-D)."""
    e = C_ - V
    return ((e @ G) * e).sum() if G.ndim == 2 else (e.square() * G).sum()


def record(rows, name, mode, d, w, fallback, seconds):
    rows.append(dict(parameter=name, mode=mode, d0=None if d is None else d.detach().cpu().tolist(),
                     weights=w.detach().cpu().tolist(), fallback_to_reference=fallback, seconds=seconds))


def pi_fixed(beta_raw, tasks, gamma):
    """run.self_beta: pi = beta^gamma / mean in float64 (numpy), then float32."""
    pi = np.array([beta_raw[t] ** gamma for t in tasks])
    pi = pi / pi.mean()
    return torch.tensor(pi, dtype=torch.float32)


def pi_hpo(beta_raw, tasks, gamma):
    """independent_hpo/tune.pi_for: float32 torch."""
    x = torch.tensor([beta_raw[t] ** gamma for t in tasks])
    return x / x.mean()


# ------------------------------------------------------------------------------------------------ reference
class Reference:
    """The method's own deployed model C (reforge_pp.py anchor output) and its merged artifact.
    theta0 / tensors / state use store keys; state = merge_job.model_state(theta0, tensors, "tau", lam) is checked
    torch.equal against anchor.pt."""

    def __init__(self, n, m, theta0=None, root=None):
        d = Path(root) if root else ref_dir(n, m)
        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text())
        assert self.meta["method"] == m and str(self.meta["set"]) == str(n), (self.meta["method"], self.meta["set"], m, n)
        self.params = self.meta["params"]
        self.tensors, kind, self.merged_meta = MJ.load_merged_file(self.meta["merged"])
        assert kind == "tau" and self.meta["merged_kind"] == "tau", f"{m}: reference artifact kind {kind}"
        self.lam = float(self.meta["scale"])
        if theta0 is None:
            from common import TVStore
            theta0 = TVStore().theta0()
        self.theta0 = theta0
        self.state = MJ.model_state(theta0, self.tensors, "tau", self.lam)
        anchor = C.to_store_keys(torch.load(d / "anchor.pt", map_location="cpu"))
        assert set(anchor) == set(self.state) and all(torch.equal(anchor[k], self.state[k]) for k in anchor), \
            f"{d}/anchor.pt != theta_0 + {self.lam} * {self.meta['merged']}"
        self.sha256 = hashlib.sha256((d / "anchor.pt").read_bytes()).hexdigest()


def deploy(ref, changed, fallback, lam):
    """Deployed weights (store keys): fallback keys = C's own weights; other keys theta_0 + lam * tau with tau = the
    re-merged value (changed) or C's artifact (keys the method does not reweight). With lam = C's lambda an unchanged
    key equals C bitwise (merge_job.model_state's expression)."""
    out = {}
    for k in ref.theta0:
        if k in fallback:
            out[k] = ref.state[k]
        else:
            out[k] = ref.theta0[k] + lam * (changed[k] if k in changed else ref.tensors[k])
    for k, v in out.items():
        assert bool(torch.isfinite(v).all()), f"non-finite deployed weights: {k}"
    return out


def load_beta(n, m, tasks):
    f = beta_file(n, m)
    rec = json.loads(f.read_text())
    assert rec["tasks"] == list(tasks), f"{f}: task list differs from the set {n}"
    assert Path(rec["anchor_dir"]).resolve() == ref_dir(n, m).resolve(), \
        f"{f} was measured at {rec['anchor_dir']}, not at the reference {ref_dir(n, m)}"
    return rec


# ------------------------------------------------------------------------------------------------ RegMean
@torch.no_grad()
def regmean_variants(ref, experts, keys, gram_handles, ratios, labels, device, logs=None):
    """algorithms.regmean_weighted for several ratios / weight vectors in one pass over the keys.
    experts.get(key) -> [theta_t]; gram_handles[t]: task t's stored Grams (merge_job.gram_name keys; safetensors handle
    or dict); labels {label: (mode, pi)}. d_t uses C = ref.state (the deployed RegMean weights) and the reduced Gram of
    each ratio; the re-merge is merge_job.regmean_key (FusionBench merging_with_regmean_weights, CPU) on q_t G_t.
    -> {(ratio, label): (changed {key: tau = theta - theta_0}, fallback keys)}; logs[(ratio, label)] = module records."""
    from fusion_bench.method.regmean.regmean import reduce_non_diagonal_elements
    out = {(r, lab): ({}, set()) for r in ratios for lab in labels}
    logs = {} if logs is None else logs
    for k in keys:
        g = MJ.gram_name(k)
        if g is None:                                     # biases, LayerNorms, embeddings: plain mean = C
            continue
        module = k[:-len(".weight")]
        thetas = experts.get(k)
        grams = [MJ._get(h, g) for h in gram_handles]
        Cm = ref.state[k].to(device)
        for r in ratios:
            t0 = time.time()
            d = torch.stack([drift(Cm, v.to(device), reduce_non_diagonal_elements(gr.to(device), r))
                             for v, gr in zip(thetas, grams)])
            for lab, (mode, pi) in labels.items():
                t1 = time.time()
                w, fb = task_weights(mode, pi.to(device), d)
                if fb:
                    out[(r, lab)][1].add(k)
                else:
                    # scalar task weights commute with RegMean's non-diagonal shrinkage (B/32 comment)
                    weighted = [{module: gr * float(w[t])} for t, gr in enumerate(grams)]
                    out[(r, lab)][0][k] = MJ.regmean_key(k, thetas, weighted, [r])[r] - ref.theta0[k]
                # seconds: this weight vector's re-merge + its share of the d computation
                record(logs.setdefault((r, lab), []), k, mode, d, w, fb, time.time() - t1 + (t1 - t0) / len(labels))
        del thetas, grams
    return out


# ------------------------------------------------------------------------------------------------ LOT
@torch.no_grad()
def lot_variants(rows, stats, names, C_tv, labels, device, logs=None):
    """algorithms.lot_weighted, streamed over tasks, several weight vectors at once. rows.get(key, [t]) -> tau_t;
    stats[t].get_tensor(key) (or stats[t][key]) -> G_t (extra_baselines.lot_task_grams); names: the keys with
    statistics; C_tv[key]: the deployed reference task vector. Linear keys on `device`, LayerNorm keys on the CPU (as
    the reference). -> {label: (changed {key: T*}, fallback keys)}."""
    import extra_baselines as X
    get = lambda t, k: stats[t].get_tensor(k) if hasattr(stats[t], "get_tensor") else stats[t][k]   # noqa: E731
    out = {lab: ({}, set()) for lab in labels}
    logs = {} if logs is None else logs
    T = rows.T
    for k in names:
        t0 = time.time()
        linear = X.lot_kind(k) == "linear"
        dev = torch.device(device) if linear else torch.device("cpu")
        Cm = C_tv[k].to(dev)
        d = torch.stack([drift(Cm, rows.get(k, [t])[0].to(dev), get(t, k).to(dev)) for t in range(T)])
        ws = {lab: task_weights(mode, pi.to(dev), d) for lab, (mode, pi) in labels.items()}
        acc = {lab: [None, None] for lab, (w, fb) in ws.items() if not fb}
        if acc:
            for t in range(T):
                g = get(t, k).to(dev)
                V = rows.get(k, [t])[0].to(dev)
                for lab, a in acc.items():
                    G = g * ws[lab][0][t]
                    cross = G @ V.T if linear else G * V
                    a[0] = a[0] + G if a[0] is not None else G
                    a[1] = a[1] + cross if a[1] is not None else cross
                del g, V
        for lab, (w, fb) in ws.items():
            if fb:
                out[lab][1].add(k)
            else:
                lhs, rhs = acc[lab]
                if linear:
                    out[lab][0][k] = (torch.linalg.pinv(lhs) @ rhs).T.cpu()
                else:
                    out[lab][0][k] = (rhs / torch.where(lhs == 0, torch.tensor(1e-10), lhs)).cpu()
            record(logs.setdefault(lab, []), k, labels[lab][0], d, w, fb, (time.time() - t0) / len(labels))
        del acc
    return out


def lot_stat_names(stats0, keys):
    have = set(stats0.keys()) if hasattr(stats0, "keys") else set(stats0)
    return [k for k in keys if k in have]


# ------------------------------------------------------------------------------------------------ WUDI
@torch.no_grad()
def _wudi_d(V, Cm, device):
    """algorithms.wudi_weighted's d (and its zero-denominator error) for one 2-D key."""
    tvs = V.to(device)
    T = tvs.shape[0]
    norm2 = torch.square(torch.norm(tvs.reshape(T, -1), p=2, dim=-1))
    if bool(torch.any(norm2 <= 0)):
        raise ValueError("Native WUDI has undefined zero-vector denominator")
    product = (Cm.to(device).unsqueeze(0) - tvs) @ tvs.transpose(1, 2)
    return (product.square() / norm2[:, None, None]).sum((1, 2))


def wudi_key_variant(V, Cm, mode, pi, iters, device):
    """One 2-D key: d at C, weights, then merge_job.wudi_key (native init / Adam / lr / loss) with the weights.
    -> (snapshots {N: tau} or None on fallback, d, w, fallback)."""
    d = _wudi_d(V, Cm, device)
    w, fb = task_weights(mode, pi.to(d.device), d)
    if fb:
        return None, d, w, fb
    return MJ.wudi_key(V, iters, device, weights=w), d, w, fb


def wudi_2d_keys(theta0):
    """Keys WUDI optimises (2-D, as wudi_merging's len(shape) == 2); the others are the task-vector mean = C."""
    return [k for k, v in theta0.items() if v.dim() == 2]


def wudi_label_spec(n, label, ref, beta, tasks, small=False):
    """label fixed_<variant>: C's own iter_num, gamma 0.5 (run.py pi), C = lam * tau (run.py: the exact WUDI output);
    label hpo_<variant>_g<gamma>: the ITERS trajectory, tune.py pi, C = C_theta - theta_0 (tune.py)."""
    if label.startswith("fixed_"):
        mode = label[len("fixed_"):]
        pi = pi_fixed(beta["beta_raw"], tasks, FIXED_GAMMA)
        iters = [int(ref.params["iter_num"])]
        c_of = lambda k: ref.lam * ref.tensors[k]                    # noqa: E731
    else:
        assert label.startswith("hpo_"), label
        mode, g = label[len("hpo_"):].rsplit("_g", 1)
        pi = pi_hpo(beta["beta_raw"], tasks, float(g))
        iters = list(grid("ITERS", small))
        c_of = lambda k: ref.state[k] - ref.theta0[k]                # noqa: E731
    assert mode in MODES, label
    return mode, pi, iters, c_of


def wudi_label_run(n, label, ref, beta, tasks, rows, device, shard=None, small=False):
    """Per-key results of one WUDI variant under WORK/reweight/wudi/<n>/<label>/ (resumable; shard (i, k) does the keys
    with index % k == i)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    mode, pi, iters, c_of = wudi_label_spec(n, label, ref, beta, tasks, small)
    d = wudi_keys_dir(n, label)
    d.mkdir(parents=True, exist_ok=True)
    keys = wudi_2d_keys(ref.theta0)
    mine = [k for i, k in enumerate(keys) if shard is None or i % shard[1] == shard[0]]
    for j, k in enumerate(mine):
        f = d / f"{MJ._safe(k)}.safetensors"
        if f.exists():
            with safe_open(str(f), "pt") as h:
                rec = json.loads(h.metadata()["rec"])
            if rec["fallback"] or all(int(i) in rec["iters"] for i in iters):
                continue
        t0 = time.time()
        snaps, dd, w, fb = wudi_key_variant(rows.get(k), c_of(k), mode, pi, iters, device)
        rec = {"key": k, "label": label, "mode": mode, "iters": iters, "d0": dd.cpu().tolist(), "weights": w.cpu().tolist(),
               "fallback": fb, "seconds": time.time() - t0}
        tensors = {"_fallback": torch.zeros(1)} if fb else {f"it{i}": v.contiguous() for i, v in snaps.items()}
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        save_file(tensors, str(tmp), metadata={"rec": json.dumps(rec)})
        os.replace(tmp, f)
        print(f"[wudi {label}] {j + 1}/{len(mine)} {k} fallback={fb} {rec['seconds']:.1f}s", flush=True)
    return d


def wudi_label_load(n, label, keys, iters):
    """-> ({N: changed}, fallback keys, module records) from the per-key files (all keys must exist)."""
    from safetensors import safe_open
    d = wudi_keys_dir(n, label)
    changed, fallback, logs = {N: {} for N in iters}, set(), []
    for k in keys:
        f = d / f"{MJ._safe(k)}.safetensors"
        assert f.exists(), f"WUDI {label}: key {k} not computed ({f})"
        with safe_open(str(f), "pt") as h:
            rec = json.loads(h.metadata()["rec"])
            if rec["fallback"]:
                fallback.add(k)
            else:
                for N in iters:
                    changed[N][k] = h.get_tensor(f"it{N}")
        logs.append(dict(parameter=k, mode=rec["mode"], d0=rec["d0"], weights=rec["weights"],
                         fallback_to_reference=rec["fallback"], seconds=rec["seconds"]))
    return changed, fallback, logs


# ------------------------------------------------------------------------------------------------ io helpers
def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False, default=str))
    os.replace(tmp, path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Scorer:
    """ValCache val score of a deployed state (store keys) = the B/32 cache.score on the CLIPVisionModel holding it;
    precision stage valcache (both TF32 flags off, as run.py / tune.py)."""

    def __init__(self, tasks, device):
        import common as P
        from transformers import CLIPVisionModel
        self.P = P
        self.heads = P.heads(device, tasks)
        self.proj = P.clip_parts(device)[0].visual_projection
        self.cache = P.ValCache(tasks, device)
        self.model = CLIPVisionModel.from_pretrained(C.MODEL_ID).to(device).eval()

    @torch.no_grad()
    def score(self, state):
        with self.P.precision("valcache"):
            self.model.load_state_dict(C.to_hf_keys(state))
            return self.cache.score(self.model.vision_model, self.proj, self.heads)


def _gpu():
    from common import device_name
    return device_name(0)


def _common(n, m):
    tasks = C.task_sets()[str(n)]
    ref = Reference(n, m)
    beta = load_beta(n, m, tasks)
    return tasks, ref, beta


def _gram_handles(k, tasks):
    from safetensors import safe_open
    gdir = C.WORK / "grams" / f"n{int(k)}"
    return [safe_open(str(gdir / f"{t}.safetensors"), "pt") for t in tasks], \
        {t: json.loads((gdir / f"{t}.json").read_text())["n_used"] for t in tasks}


def _lot_stats(tasks):
    from safetensors import safe_open
    return [safe_open(str(lot_stats_path(t)), "pt") for t in tasks]


def _cleanup_wudi(n, labels):
    if os.environ.get("MB_RW_KEEP_KEYS") == "1":
        return
    for lab in labels:
        shutil.rmtree(wudi_keys_dir(n, lab), ignore_errors=True)


def _provenance(n, m, ref, beta, extra):
    return {"n": str(n), "method": m, "reference_dir": str(ref.dir), "reference_sha256": ref.sha256,
            "reference_params": ref.params, "reference_lambda": ref.lam, "reference_merged": ref.meta["merged"],
            "beta_file": str(beta_file(n, m)), "beta_sha256": _sha(beta_file(n, m)), "gpu": _gpu(),
            "torch": torch.__version__, "config": C.describe(),
            "engine": "merging_benchmark native merges (merge_job / extra_baselines) + ValCache val", **extra}


# ------------------------------------------------------------------------------------------------ commands
def cmd_lotstats(task):
    """Per-task LOT statistics G_t of extra_baselines.lot_tau (theta_0 + 1 * tau_t, the 64 exemplars of
    lot_exemplars, stage fb as the native LOT merge)."""
    import extra_baselines as X
    from common import precision
    from safetensors.torch import save_file
    task = C.data_name(task)
    f = lot_stats_path(task)
    if f.exists():
        print("exists", f, flush=True)
        return
    t0 = time.time()
    rows = MJ.StoreRows([task])
    theta0 = rows.theta0()
    x, rec = X.lot_exemplars(task)
    assert len(rec["positions"]) == X.LOT_NUM == LOT_NUM and X.LOT_SEED == LOT_SEED
    with precision("fb"):
        G = X.lot_task_grams(theta0, rows, rows.keys, 0, X._model_loader(C.DEVICE), x, C.DEVICE)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".tmp{os.getpid()}")
    save_file({k: v.contiguous() for k, v in G.items()}, str(tmp), metadata={"task": task, "num_exemplars": str(LOT_NUM)})
    os.replace(tmp, f)
    _write(f.with_suffix(".json"), {"task": task, "num_exemplars": LOT_NUM, "seed": LOT_SEED, "exemplars": rec,
                                    "keys": sorted(G), "precision": "fb", "model_id": C.MODEL_ID, "backbone": C.BACKBONE,
                                    "seconds": round(time.time() - t0)})
    print(f"LOTSTATS_DONE {task} {len(G)} keys ({time.time() - t0:.0f}s)", flush=True)


def cmd_wudikeys(n, label, shard, small):
    from common import precision
    tasks, ref, beta = _common(n, "wudi")
    with precision("fb"):
        wudi_label_run(n, label, ref, beta, tasks, MJ.StoreRows(tasks), C.DEVICE, shard, small)


def cmd_fixed(n, m):
    """Batch 5: run.py on the package (reference + beta from their own jobs)."""
    from common import precision
    n = str(n)
    out = fixed_dir(n, m)
    if (out / "DONE.json").exists():
        print("already complete", out, flush=True)
        return
    torch.manual_seed(0)
    np.random.seed(0)
    tasks, ref, beta = _common(n, m)
    device = C.DEVICE0
    pi = pi_fixed(beta["beta_raw"], tasks, FIXED_GAMMA)
    labels = {mode: (mode, pi) for mode in MODES if mode != "baseline"}
    prov = _provenance(n, m, ref, beta, {
        "gamma": FIXED_GAMMA, "pi": dict(zip(tasks, pi.tolist())), "reference_merge_seconds": ref.meta.get("merge_seconds"),
        "beta_seconds": beta.get("seconds"),
        "selection": "No new search: the reference's own val-selected hyper-parameters; all four variants reported"})
    _write(out / "provenance.json", prov)
    t0 = time.time()
    logs = {}
    with precision("fb"):
        if m == "regmean":
            k, r = int(ref.params["num_regmean_examples"]), float(ref.params["reduce_non_diagonal_ratio"])
            handles, used = _gram_handles(k, tasks)
            prov["regmean_images_used"] = used
            res = regmean_variants(ref, MJ.Experts(tasks), list(ref.theta0), handles, [r], labels, device, logs)
            built = {lab: res[(r, lab)] for lab in labels}
            logs = {lab: logs.get((r, lab), []) for lab in labels}
        elif m == "lot":
            rows = MJ.StoreRows(tasks)
            stats = _lot_stats(tasks)
            names = lot_stat_names(stats[0], rows.keys)
            C_tv = {k: ref.state[k] - ref.theta0[k] for k in names}
            ones = torch.ones(len(tasks))
            built = lot_variants(rows, stats, names, C_tv, {**labels, "_native": ("baseline", ones)}, device, logs)
            nat = built.pop("_native")[0]
            prov["lot_native_rebuild_max_abs_diff"] = max(float((nat[k] - ref.tensors[k]).abs().max()) for k in names)
            print(f"[lot] all-ones rebuild vs the native artifact: max |diff| {prov['lot_native_rebuild_max_abs_diff']:.3g}",
                  flush=True)
        else:
            rows = MJ.StoreRows(tasks)
            keys = wudi_2d_keys(ref.theta0)
            N = int(ref.params["iter_num"])
            built = {}
            for lab in labels:
                wudi_label_run(n, f"fixed_{lab}", ref, beta, tasks, rows, device)
                ch, fb, lg = wudi_label_load(n, f"fixed_{lab}", keys, [N])
                built[lab], logs[lab] = (ch[N], fb), lg
    merge_seconds = time.time() - t0
    prov["variants_build_seconds"] = merge_seconds
    _write(out / "provenance.json", prov)
    scorer = Scorer(tasks, device)
    for mode in MODES:
        dest = out / mode
        t1 = time.time()
        if mode == "baseline":
            state, rows_, nfb = ref.state, [], 0
        else:
            changed, fb = built[mode]
            state, rows_, nfb = deploy(ref, changed, fb, ref.lam), logs.get(mode, []), len(fb)
        mean, accs = scorer.score(state)
        rec = {"mode": mode, "method": m, "n": n, "gamma": FIXED_GAMMA, "val_mean": mean, "val_accs": accs,
               "merge_seconds": sum(r["seconds"] for r in rows_) if mode != "baseline" else 0.0,
               "variants_build_seconds": merge_seconds, "reference": str(ref.dir), "beta": str(beta_file(n, m)),
               "params": ref.params, "reference_merge_seconds": ref.meta.get("merge_seconds"),
               "beta_seconds": beta.get("seconds"), "gpu": prov["gpu"], "fallback_modules": nfb,
               "test_report": str(C.RUNS / n / (f"tuned_{m}" if mode == "baseline" else fixed_name(m, mode)) / "report.json")}
        if mode != "baseline":
            MJ.save_merged(n, f"rw_{m}", f"fixed_{mode}", state, "theta",
                           {"set": n, "method": m, "variant": mode, "gamma": FIXED_GAMMA, "reference": str(ref.dir),
                            "reference_params": ref.params, "lambda": ref.lam, "tasks": tasks, "backbone": C.BACKBONE,
                            "fallback_keys": sorted(fb)})
        _write(dest / "weights.json", {"tasks": tasks, "modules": rows_})
        _write(dest / "result.json", rec)
        print(f"[RESULT] {n} {m} {mode} val {mean:.4f} ({time.time() - t1:.0f}s, fallback modules {nfb})", flush=True)
        del state
    _write(out / "DONE.json", {"method": m, "n": n, "modes": list(MODES), "total_seconds": time.time() - t0})
    if m == "wudi":
        _cleanup_wudi(n, [f"fixed_{lab}" for lab in labels])


class Trials:
    """tune.py Scores: trials.json (resumable), best_<mode>.json + the best model per variant. The best is the first
    maximum in the canonical candidate order (order index given by the caller), whatever the evaluation order."""

    def __init__(self, out, n, m, group):
        self.out, self.n, self.m, self.group = out, n, m, group
        f = out / "trials.json"
        self.records = json.loads(f.read_text()) if f.exists() else []

    @staticmethod
    def key(mode, params):
        return json.dumps([mode, params], sort_keys=True)

    def has(self, mode, params):
        return any(self.key(mode, params) == self.key(r["mode"], r["params"]) for r in self.records)

    def add(self, mode, params, order, state, mean, accs, seconds):
        prior = [r for r in self.records if r["mode"] == mode]
        best = max(prior, key=lambda r: (r["val_mean"], -r["order"])) if prior else None
        row = {"mode": mode, "params": params, "order": order, "val_mean": mean, "val_accs": accs, "merge_seconds": seconds}
        if best is None or mean > best["val_mean"] or (mean == best["val_mean"] and order < best["order"]):
            MJ.save_merged(self.n, f"rwhpo_{self.m}", f"{self.group}__best_{mode}", state, "theta",
                           {"set": self.n, "method": self.m, "group": self.group, "variant": mode, "params": params,
                            "val_mean": mean, "backbone": C.BACKBONE})
            _write(self.out / f"best_{mode}.json", row)
        self.records.append(row)
        _write(self.out / "trials.json", self.records)
        print(f"[VAL] {self.m} {self.group} {mode} {json.dumps(params)} {mean:.4f}", flush=True)


def _labels_hpo(beta, tasks, small):
    """B/32 candidate order: for mode in MODES, for gamma in (GAMMAS if beta / both else [0])."""
    out = {}
    for mode in MODES:
        for g in (grid("GAMMAS", small) if mode in ("beta", "both") else (0.0,)):
            out[(mode, g)] = (mode, pi_hpo(beta["beta_raw"], tasks, g))
    return out


def cmd_hpo(n, m, group, small):
    """Batch 6: independent_hpo/tune.py for one (n, method, group) on the package."""
    from common import precision
    n = str(n)
    assert group in hpo_groups(m, small), (m, group)
    out = hpo_dir(n, m, group)
    if (out / "DONE.json").exists():
        print("already complete", out, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    tasks, ref, beta = _common(n, m)
    device = C.DEVICE0
    start = time.time()
    prov = _provenance(n, m, ref, beta, {"group": group, "small_grid": small,
                                         "grids": SMALL_GRIDS if small else GRIDS,
                                         "selection": "mean ValCache val accuracy only; test only after finalize"})
    _write(out / "provenance.json", prov)
    scorer = Scorer(tasks, device)
    tr = Trials(out, n, m, group)
    if m == "regmean":
        k = int(group[len("examples"):])
        labels = _labels_hpo(beta, tasks, small)
        ratios = list(grid("RATIOS", small))
        order = {(mode, g, r): i for i, ((mode, g), r) in
                 enumerate((lab, r) for lab in labels for r in ratios)}
        prm = lambda g, r: {"num_regmean_examples": k, "reduce_non_diagonal_ratio": r, "gamma": g}   # noqa: E731
        handles, used = _gram_handles(k, tasks)
        _write(out / "calibration_indices.json", {"grams": str(C.WORK / "grams" / f"n{k}"), "n_used": used})
        chunk = int(os.environ.get("MB_RW_RATIO_CHUNK", "0")) or len(ratios)
        for i in range(0, len(ratios), chunk):
            rs = ratios[i:i + chunk]
            todo = [(lab, r) for lab in labels for r in rs if not tr.has(lab[0], prm(lab[1], r))]
            if not todo:
                continue
            t0 = time.time()
            with precision("fb"):
                res = regmean_variants(ref, MJ.Experts(tasks), list(ref.theta0), handles, rs, labels, device)
            secs = (time.time() - t0) / (len(rs) * len(labels))
            for (mode, g), r in sorted(todo, key=lambda x: order[(x[0][0], x[0][1], x[1])]):
                changed, fb = res[(r, (mode, g))]
                state = deploy(ref, changed, fb, ref.lam)
                mean, accs = scorer.score(state)
                tr.add(mode, prm(g, r), order[(mode, g, r)], state, mean, accs, secs)
                del state
            del res
    elif m == "lot":
        labels = _labels_hpo(beta, tasks, small)
        scales = list(grid("SCALES", small))
        rows = MJ.StoreRows(tasks)
        stats = _lot_stats(tasks)
        names = lot_stat_names(stats[0], rows.keys)
        _write(out / "calibration_indices.json", {t: json.loads(lot_stats_path(t).with_suffix(".json").read_text())["exemplars"]
                                                  for t in tasks})
        prm = lambda g, s: {"scaling_factor": s, "gamma": g, "num_exemplars": LOT_NUM, "exemplar_seed": LOT_SEED}  # noqa: E731
        todo = [lab for lab in labels if not all(tr.has(lab[0], prm(lab[1], s)) for s in scales)]
        built, secs = {}, 0.0
        need = {lab: v for lab, v in labels.items() if lab in todo and lab[0] != "baseline"}
        if need:
            t0 = time.time()
            C_tv = {kk: ref.state[kk] - ref.theta0[kk] for kk in names}
            with precision("fb"):
                built = lot_variants(rows, stats, names, C_tv, need, device)
            secs = (time.time() - t0) / len(need)
        i = 0
        for lab in labels:
            for s in scales:
                p = prm(lab[1], s)
                if lab in todo and not tr.has(lab[0], p):
                    # baseline = the native LOT artifact (= sum-of-ones rebuild) at scale s
                    changed, fb = built[lab] if lab[0] != "baseline" else ({}, set())
                    state = deploy(ref, changed, fb, s)
                    mean, accs = scorer.score(state)
                    tr.add(lab[0], p, i, state, mean, accs, secs if lab[0] != "baseline" else 0.0)
                    del state
                i += 1
    else:
        mode, g = group.rsplit("_g", 1)
        label = f"hpo_{group}"
        iters = list(grid("ITERS", small))
        rows = MJ.StoreRows(tasks)
        keys = wudi_2d_keys(ref.theta0)
        if not all(tr.has(mode, {"iter_num": N, "gamma": float(g)}) for N in iters):
            t0 = time.time()
            with precision("fb"):
                wudi_label_run(n, label, ref, beta, tasks, rows, device, None, small)
            changed, fb, logs = wudi_label_load(n, label, keys, iters)
            _write(out / "weights.json", {"tasks": tasks, "modules": logs})
            secs = sum(r["seconds"] for r in logs)
            for i, N in enumerate(iters):
                p = {"iter_num": N, "gamma": float(g)}
                if tr.has(mode, p):
                    continue
                state = deploy(ref, changed[N], fb, ref.lam)
                mean, accs = scorer.score(state)
                tr.add(mode, p, i, state, mean, accs, secs)
                del state
            print(f"[wudi {label}] trajectory + val {time.time() - t0:.0f}s", flush=True)
    _write(out / "DONE.json", {"seconds": time.time() - start, "trials": len(tr.records)})
    if m == "wudi":
        _cleanup_wudi(n, [f"hpo_{group}"])


def cmd_finalize(n, m, small):
    """independent_hpo/finalize.py's selection: per variant the highest val over the groups' bests, ties to the lexically
    first group; no test data read. Writes the selections the test chunks read."""
    n = str(n)
    root = hpo_dir(n, m)
    groups = hpo_groups(m, small)
    missing = [g for g in groups if not (root / g / "DONE.json").exists()]
    assert not missing, f"HPO groups not done: {missing}"
    choices = {}
    for mode in MODES:
        cands, n_trials = [], 0
        for g in groups:
            f = root / g / f"best_{mode}.json"
            if f.exists():
                rec = json.loads(f.read_text())
                cands.append((float(rec["val_mean"]), g, rec))
            n_trials += sum(r["mode"] == mode for r in json.loads((root / g / "trials.json").read_text()))
        assert cands, (m, mode)
        val, g, rec = sorted(cands, key=lambda x: (-x[0], x[1]))[0]
        merge = {"mdir": f"rwhpo_{m}", "tag": f"{g}__best_{mode}", "lambda": None, "kind": "theta"}
        assert MJ.merged_path(n, merge["mdir"], merge["tag"]).exists(), merge
        sel = {"params": rec["params"], "val_avg": val / 100.0, "val_mean_valcache": val, "n_trials": n_trials,
               "selection": "independent HPO per variant: max ValCache mean val accuracy (%), ties -> lexically first "
                            "group, then first candidate in the B/32 order",
               "group": g, "variant": mode, "method": m, "merge": merge, "small_grid": small}
        choices[mode] = sel
        _write(C.RUNS / n / hpo_name(m, mode) / "selected.json", sel)
        print(f"SELECTED {n} {m} {mode}: {g} {json.dumps(rec['params'])} val {val:.4f}", flush=True)
    _write(root / "final" / "validation_selection.json", choices)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lotstats")
    p.add_argument("task")
    p = sub.add_parser("wudikeys")
    p.add_argument("n", choices=["8", "14", "20", "50", "100"])
    p.add_argument("label")
    p.add_argument("--shard", default=None, help="i,k")
    p.add_argument("--small-grid", action="store_true")
    p = sub.add_parser("fixed")
    p.add_argument("n", choices=["8", "14", "20", "50", "100"])
    p.add_argument("method", choices=METHODS)
    for c in ("hpo", "finalize"):
        p = sub.add_parser(c)
        p.add_argument("n", choices=["8", "14", "20", "50", "100"])
        p.add_argument("method", choices=METHODS)
        if c == "hpo":
            p.add_argument("--group", required=True)
        p.add_argument("--small-grid", action="store_true")
    a = ap.parse_args(argv)
    if os.environ.get("MB_RW_THREADS"):                  # default: torch's (as the native merges)
        torch.set_num_threads(int(os.environ["MB_RW_THREADS"]))
    if a.cmd == "lotstats":
        cmd_lotstats(a.task)
    elif a.cmd == "wudikeys":
        cmd_wudikeys(a.n, a.label, tuple(int(x) for x in a.shard.split(",")) if a.shard else None, a.small_grid)
    elif a.cmd == "fixed":
        cmd_fixed(a.n, a.method)
    elif a.cmd == "hpo":
        cmd_hpo(a.n, a.method, a.group, a.small_grid)
    else:
        cmd_finalize(a.n, a.method, a.small_grid)


if __name__ == "__main__":
    main()
