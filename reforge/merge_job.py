#!/usr/bin/env python3
"""Merged models of the FusionBench methods for one task set (porting plan P2), streamed key by key from the
task-vector store (tv/) and the expert checkpoints, with FusionBench 0.2.33's numerics op for op.
(The 2026-09-30 version of this file is in results/legacy_val256_2026-09-30/code/.)

Output: WORK/merged/<n>/<method>/<tag>.safetensors (store keys; metadata "kind" and "meta") with
  kind "tau"   : a task vector; the evaluated model is theta_0 + lambda * tau (FusionBench: state_dict_add(theta_0,
                 state_dict_mul(tau, scaling_factor)) = theta_0 + sf * tau, elementwise the same expression);
  kind "theta" : the merged weights themselves (FusionBench loads them into the pretrained model).
Methods (B/32 reference = fb/sweep.py on FusionBench; where FusionBench runs a step on the CPU, so does this file):
  task_arithmetic  tau = (((tau_1 + tau_2) + tau_3) + ...)                              tag sum            CPU
                   (task_arithmetic: state_dict_sub per model, state_dict_add in model order)
  ties_merging     FusionBench TiesMergingAlgorithm: per task the threshold = kthvalue(|tau_t|, d - int(d K)) over the
                   whole flattened task vector, trimmed = tau * (|tau| >= thr), sign = sign(sum_t trimmed) with zeros set
                   to sign(sum of all signs) (resolve_sign), disjoint_merge(merge_func) (FusionBench's own function);
                   key by key with the global thresholds / majority sign      tag k<thr>_<mf>     CPU
  iso_c, iso_cts   fusion_bench iso_c / iso_cts called key by key (they are key-local)  tag default, frac<csf>   GPU
  wudi             fusion_bench wudi_merging's loop (Adam lr 1e-5, the same loss) key by key on the GPU, snapshots
                   after every requested iteration count (one run gives it<N> for all N); per-key results under
                   _keys_<run>/ make it resumable and shardable (params "shard": [i, k], then "assemble")   tag it<N>
                   Results are copied to the CPU with blocking copies. NOT the recorded B/32 numbers: FusionBench 0.2.33
                   wudi_merging returns non_blocking CUDA->CPU copies and WUDIMerging.run adds them to theta_0 without a
                   synchronize, so in the record the last 2-D key (B/32: encoder.layers.11.mlp.fc2.weight) and every key
                   after it (fc2.bias, layer_norm2, post_layernorm) held unfinished pinned buffers (zeros in a fresh
                   process, stale data in later trials of a sweep process). With that race closed FusionBench equals
                   this function bitwise on the same GPU (T2 2026-10-01; tests/faithfulness/wudi_fb_reference.py).
  regmean          fusion_bench merging_with_regmean_weights called key by key, Grams from grams_job.py;
                   stored as tau = theta_regmean - theta_0 (kind tau, lambda 1; the ReForge anchor code
                   reforge_pp.py adds theta_0 + tau * 1)                       tag n<k>_r<ratio>   CPU
  fisher_merging   fusion_bench get_models_fisher_norm (global, over all keys) + merging_with_fisher_weights key by
                   key (fisher_scaling_coefficients = ones(T) / T, times the normalised 1 / (norm + 1e-6) when
                   normalize; minimal_fisher_weight 1e-6), Fisher weights from fisher_job.py   tag n<k>_norm<T|F>  theta, CPU
  simple_average   ((theta_1 + theta_2) + ...) / T (SimpleAverageAlgorithm)     tag avg             theta, CPU
theta_t are read from the expert safetensors (exact fine-tuned weights; tau_t = theta_t - theta_0 from tv/ is the same
fp32 subtraction FusionBench does). Device of the CPU steps: params "device" or MB_MERGE_DEVICE (default cpu = bitwise
FusionBench; cuda is faster but not bitwise). GPU steps run under precision stage "fb". tv/ is read with
MB_TV_MODE (default here: memmap, i.e. rows per call; merges touch every key once or a few times).
Usage: merge_job.py <n> <method> '<json params>'
  task_arithmetic {}                       ties_merging {"threshold": 20, "merge_funcs": ["sum", "mean"]}
  iso_c {}   iso_cts {"frac": 0.8}         wudi {"iters": [100, ..., 6400], "run": "main"[, "shard": [i, k] | "assemble": true]}
  regmean {"num_examples": 256, "ratios": [0.5, ...]}   fisher_merging {"num_examples": 256, "normalize": [true, false]}
  simple_average {}
"""
import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

WUDI_LR = 1e-5


# ------------------------------------------------------------------------------------------------ artifacts
def fmt(v):
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, (int, str)):
        return str(v)
    return f"{float(v):g}"


def merged_path(n, mdir, tag, work=None):
    return Path(work or C.WORK) / "merged" / str(n) / mdir / f"{tag}.safetensors"


def save_merged(n, mdir, tag, tensors, kind, meta, work=None):
    assert kind in ("tau", "theta"), kind
    p = merged_path(n, mdir, tag, work)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    save_file({k: v.detach().to("cpu", torch.float32).contiguous() for k, v in tensors.items()}, str(tmp),
              metadata={"kind": kind, "meta": json.dumps({**meta, "kind": kind})})
    os.replace(tmp, p)
    print("SAVED", p, flush=True)
    return p


def load_merged(n, mdir, tag, work=None):
    """-> (tensors {store key: fp32 CPU}, kind, meta)."""
    return load_merged_file(merged_path(n, mdir, tag, work))


def load_merged_file(path):
    """(tensors, kind, meta) of a merged artifact. kind = the safetensors metadata "kind" ("tau" | "theta"); a file
    without it (written outside this module, e.g. by the T3 faithfulness test) counts as "tau"."""
    with safe_open(str(path), "pt") as f:
        md = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    kind = md.get("kind", "tau")
    assert kind in ("tau", "theta"), f"{path}: unknown kind {kind!r}"
    return tensors, kind, json.loads(md.get("meta", "{}"))


def model_state(theta0, tensors, kind, lam):
    """Weights of the evaluated model (store keys, fp32 CPU): theta_0 + lam * tau, or theta."""
    assert set(tensors) == set(theta0), (sorted(set(theta0) ^ set(tensors))[:5])
    if kind == "theta":
        return {k: tensors[k] for k in theta0}
    return {k: theta0[k] + lam * tensors[k] for k in theta0}


# ------------------------------------------------------------------------------------------------ inputs
class StoreRows:
    """Task vectors of `tasks` from common.TVStore (rows in task order): get(key[, which]) -> [T or len(which), ...]."""

    def __init__(self, tasks, mode=None):
        from common import TVStore
        self.store = TVStore(mode=mode or os.environ.get("MB_TV_MODE", "memmap"))
        self.ridx = self.store.row_index(tasks)
        self.T = len(tasks)
        self.keys = list(self.store.keys)

    def theta0(self):
        return self.store.theta0()

    def get(self, key, which=None):
        r = self.ridx if which is None else [self.ridx[i] for i in which]
        return self.store.rows(key, r)


class DictRows:
    """Task vectors from in-memory state dicts (tests)."""

    def __init__(self, tvs):
        self.tvs = tvs
        self.T = len(tvs)
        self.keys = list(tvs[0])

    def get(self, key, which=None):
        which = range(self.T) if which is None else which
        return torch.stack([self.tvs[i][key] for i in which])


class Experts:
    """theta_t of `tasks` read key by key from <ckpt_dir(task)>/model.safetensors (fp32, exact)."""

    def __init__(self, tasks):
        self.files = [safe_open(str(C.ckpt_dir(t) / "model.safetensors"), "pt") for t in tasks]
        self.T = len(tasks)

    def get(self, key):
        return [f.get_tensor(C.HF_PREFIX + key).float() for f in self.files]


class DictExperts:
    def __init__(self, sds):
        self.sds = sds
        self.T = len(sds)

    def get(self, key):
        return [sd[key] for sd in self.sds]


# ------------------------------------------------------------------------------------------------ methods
def ta_sum(rows, keys):
    out = {}
    for k in keys:
        v = rows.get(k)
        acc = v[0].clone()
        for i in range(1, v.shape[0]):
            acc = acc + v[i]
        out[k] = acc
    return out


def ties_thresholds(rows, keys, threshold, device="cpu"):
    """Per-task kth values of FusionBench topk_values_mask (K = threshold / 100 if > 1) over the whole flattened
    task vector; kthvalue is exact, so the device does not matter."""
    K = threshold / 100 if threshold > 1 else threshold
    thr = []
    for t in range(rows.T):
        flat = torch.cat([rows.get(k, [t]).reshape(-1) for k in keys]).to(device)
        d = flat.numel()
        kk = d - int(d * K)
        thr.append(flat.abs().kthvalue(kk).values.cpu())
        del flat
    return torch.stack(thr)


def ties_merge(rows, keys, threshold, merge_funcs, device="cpu", thr=None):
    """FusionBench TiesMergingAlgorithm (ties_merging_utils.ties_merging) key by key -> ({merge_func: {key: tau}}, info)."""
    from fusion_bench.method.ties_merging.ties_merging_utils import disjoint_merge
    thr = ties_thresholds(rows, keys, threshold, device) if thr is None else thr
    T = rows.T

    def trimmed(k):
        M = rows.get(k).to(device).reshape(T, -1)
        return M * (M.abs() >= thr.to(device).view(T, 1))
    signs, tot = {}, 0.0
    for k in keys:
        s = torch.sign(trimmed(k).sum(dim=0))
        tot += float(s.sum(dtype=torch.float64))
        signs[k] = s.to(torch.int8).cpu()
    majority = torch.sign(torch.tensor(tot, dtype=torch.float32)).to(device)
    out = {mf: {} for mf in merge_funcs}
    for k in keys:
        v = trimmed(k)
        s = signs[k].to(device=device, dtype=torch.float32)
        s[s == 0] = majority
        shape = rows.get(k, [0]).shape[1:]
        for mf in merge_funcs:
            out[mf][k] = disjoint_merge(v, mf, s).reshape(shape).cpu()
    return out, {"thresholds": thr.tolist(), "majority_sign": float(majority)}


def _sync(device):
    """fusion_bench's iso / TSV / WUDI helpers return non_blocking CUDA->CPU copies (pinned buffers filled later by the
    stream); synchronize before the CPU reads them."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def iso_merge(rows, keys, method, frac=None, device="cuda"):
    from fusion_bench.method.isotropic_merging.iso_utils import iso_c, iso_cts
    out = {}
    for k in keys:
        tvs = [{k: x} for x in rows.get(k)]
        with contextlib.redirect_stdout(io.StringIO()):
            r = iso_c(tvs, accelerator=device) if method == "iso_c" else \
                iso_cts(tvs, common_space_fraction=frac, accelerator=device)
        _sync(device)
        out[k] = r[k]
    return out


def tsv_merge(rows, keys, device="cuda"):
    from fusion_bench.method.task_singular_vector.utils.TSVM_utils import compute_and_sum_svd_mem_reduction
    out = {}
    for k in keys:
        tvs = [{k: x} for x in rows.get(k)]
        with contextlib.redirect_stdout(io.StringIO()):
            r = compute_and_sum_svd_mem_reduction(tvs, exclude_keys=[], accelerator=device)
        _sync(device)
        out[k] = r[k]
    return out


def wudi_key(tvs_cpu, iters, device="cuda", weights=None):
    """fusion_bench.method.wudi.wudi_merging for one key with snapshots: {N: merged tau after N iterations}.
    tvs_cpu: [T, ...] task vectors of the key (CPU). weights (reweight_transfer.py, batches 5-6): per-task aggregation
    weights w_t of the loss, sum_t w_t ||(U - V_t) V_t^T||^2 / ||V_t||^2 (B/32 reweight_transfer algorithms.wudi_weighted);
    None = the native loss (unchanged expression)."""
    iters = sorted(set(int(i) for i in iters))
    tvs = torch.stack([t.to(device=device, non_blocking=True) for t in tvs_cpu])
    num_tvs = len(tvs)
    new = torch.nn.Parameter(torch.sum(tvs, dim=0))
    out = {}
    if tvs_cpu[0].dim() == 2:
        optimizer = torch.optim.Adam([new], lr=WUDI_LR, weight_decay=0)
        l2_norms = torch.square(torch.norm(tvs.reshape(tvs.shape[0], -1), p=2, dim=-1))
        if weights is not None:
            w = weights.to(device)[:, None, None]
        want = set(iters)
        for i in range(iters[-1]):
            disturbing_vectors = new.unsqueeze(0) - tvs
            product = torch.matmul(disturbing_vectors, tvs.transpose(1, 2))
            if weights is None:
                loss = torch.sum(torch.square(product) / l2_norms.unsqueeze(-1).unsqueeze(-1))
            else:
                loss = torch.sum(torch.square(product) / l2_norms.unsqueeze(-1).unsqueeze(-1) * w)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i + 1 in want:
                out[i + 1] = new.detach().to("cpu", copy=True)
    else:
        v = (new / num_tvs).detach().to("cpu")
        out = {n: v.clone() for n in iters}
    return out


def _safe(key):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def wudi_dir(n, run, work=None):
    return merged_path(n, "wudi", "x", work).parent / f"_keys_{run}"


def wudi_run(n, rows, keys, iters, run="main", shard=None, device="cuda", work=None):
    """Per-key WUDI results under merged/<n>/wudi/_keys_<run>/<key>.safetensors (resumable, shardable)."""
    d = wudi_dir(n, run, work)
    d.mkdir(parents=True, exist_ok=True)
    mine = [k for i, k in enumerate(keys) if shard is None or i % shard[1] == shard[0]]
    for j, k in enumerate(mine):
        f = d / f"{_safe(k)}.safetensors"
        if f.exists():
            with safe_open(str(f), "pt") as g:
                have = set(g.keys())
            if all(f"it{i}" in have for i in iters):
                continue
        t0 = time.time()
        r = wudi_key(rows.get(k), iters, device)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        save_file({f"it{i}": v.contiguous() for i, v in r.items()}, str(tmp), metadata={"key": k})
        os.replace(tmp, f)
        print(f"[wudi] {j + 1}/{len(mine)} {k} {time.time() - t0:.1f}s", flush=True)
    return d


def wudi_assemble(n, keys, iters, run, meta, work=None):
    d = wudi_dir(n, run, work)
    missing = [k for k in keys if not (d / f"{_safe(k)}.safetensors").exists()]
    if missing:
        print(f"[wudi] {len(missing)} keys not done yet (e.g. {missing[:3]}); not assembling", flush=True)
        return False
    parts = {}
    for k in keys:
        with safe_open(str(d / f"{_safe(k)}.safetensors"), "pt") as g:
            parts[k] = {i: g.get_tensor(f"it{i}") for i in iters}
    for i in iters:
        save_merged(n, "wudi", f"it{i}", {k: parts[k][i] for k in keys}, "tau",
                    {**meta, "iter_num": i, "lr": WUDI_LR, "run": run}, work)
    return True


def gram_name(key):
    """store parameter key -> stored Gram key, or None (not an nn.Linear weight)."""
    if not key.endswith(".weight"):
        return None
    mod = key[:-len(".weight")]
    if re.search(r"\.self_attn\.(q|k|v)_proj$", mod):
        return re.sub(r"\.(q|k|v)_proj$", ".qkv_in", mod)
    if re.search(r"\.(self_attn\.out_proj|mlp\.fc1|mlp\.fc2)$", mod):
        return mod
    return None


def regmean_key(key, thetas, grams, ratios):
    """fusion_bench merging_with_regmean_weights for one parameter -> {ratio: merged theta}.
    grams: per task {module name: G} (empty dicts for a non-linear parameter: plain mean)."""
    from fusion_bench.method.regmean.regmean import merging_with_regmean_weights
    return {r: merging_with_regmean_weights({key: thetas}, grams, reduce_non_diagonal_ratio=r, weight_transpose=True)[key]
            for r in ratios}


def _get(h, k):
    return h.get_tensor(k) if hasattr(h, "get_tensor") else h[k]


def regmean_merge(experts, keys, gram_files, ratios):
    """-> {ratio: {key: theta}} (gram_files: per task an open safetensors handle or a dict of stored Grams)."""
    out = {r: {} for r in ratios}
    for k in keys:
        thetas = experts.get(k)
        g = gram_name(k)
        grams = [{k[:-len(".weight")]: _get(gf, g)} for gf in gram_files] if g is not None else [{} for _ in gram_files]
        for r, v in regmean_key(k, thetas, grams, ratios).items():
            out[r][k] = v
    return out


class _Lazy(dict):
    """Mapping key -> tensor loaded on demand (for fusion_bench get_models_fisher_norm)."""

    def __init__(self, handle):
        super().__init__()
        self.h = handle

    def __getitem__(self, k):
        return _get(self.h, k)


def fisher_merge(experts, keys, fisher_files, normalize_list, minimal=1e-6):
    """fusion_bench FisherMergingAlgorithm.run's merging step -> ({normalize: {key: theta}}, norms or None).
    Global norms with fusion_bench's get_models_fisher_norm (keys in state-dict order); then per key
    merging_with_fisher_weights with the coefficients it would form itself (ones(T)/T [* normalised norms])."""
    from fusion_bench.method.fisher_merging.fisher_merging import get_models_fisher_norm, merging_with_fisher_weights
    T = len(fisher_files)
    coef0 = torch.ones(T) / T
    norms, coefs = None, {}
    if any(normalize_list):
        norms = get_models_fisher_norm({k: None for k in keys}, [_Lazy(f) for f in fisher_files])
        _m = 1.0 / (norms + minimal)
        normalized = _m / _m.sum()
    for nf in normalize_list:
        coefs[nf] = coef0 * normalized if nf else coef0
    out = {nf: {} for nf in normalize_list}
    for k in keys:
        thetas = experts.get(k)
        fw = [{k: _get(f, k)} for f in fisher_files]
        for nf in normalize_list:
            out[nf][k] = merging_with_fisher_weights({k: thetas}, fw, fisher_scaling_coefficients=coefs[nf],
                                                     normalize_fisher_weight=False, minimal_fisher_weight=minimal)[k]
    return out, norms


def simple_average(experts, keys):
    out = {}
    for k in keys:
        th = experts.get(k)
        acc = th[0]
        for x in th[1:]:
            acc = acc + x
        out[k] = acc / len(th)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(n, method, params):
    from common import precision, task_sets
    n = str(n)
    tasks = task_sets()[n]
    dev_cpu = params.get("device") or os.environ.get("MB_MERGE_DEVICE", "cpu")
    rows = StoreRows(tasks)
    keys = rows.keys
    t0 = time.time()
    meta = {"set": n, "method": method, "params": params, "tasks": tasks, "backbone": C.BACKBONE, "model_id": C.MODEL_ID,
            "torch": torch.__version__, "device": dev_cpu, "store_mode": rows.store.mode}
    with precision("fb"):
        if method == "task_arithmetic":
            save_merged(n, method, "sum", ta_sum(rows, keys), "tau", meta)
        elif method == "ties_merging":
            thr = params["threshold"]
            todo = [mf for mf in params["merge_funcs"] if not merged_path(n, method, f"k{fmt(thr)}_{mf}").exists()]
            if todo:
                out, info = ties_merge(rows, keys, thr, todo, dev_cpu)
                for mf in todo:
                    save_merged(n, method, f"k{fmt(thr)}_{mf}", out[mf], "tau", {**meta, **info, "merge_func": mf})
        elif method in ("iso_c", "iso_cts"):
            tag = "default" if method == "iso_c" else f"frac{fmt(params['frac'])}"
            save_merged(n, method, tag, iso_merge(rows, keys, method, params.get("frac"), C.DEVICE), "tau", meta)
        elif method == "wudi":
            iters, run = sorted(params["iters"]), params.get("run", "main")
            if not params.get("assemble"):
                sh = params.get("shard")
                wudi_run(n, rows, keys, iters, run, tuple(sh) if sh else None, C.DEVICE)
            if params.get("assemble") or not params.get("shard"):
                assert wudi_assemble(n, keys, iters, run, meta), "WUDI keys missing"
        elif method == "regmean":
            k = int(params["num_examples"])
            ratios = [r for r in params["ratios"] if not merged_path(n, method, f"n{k}_r{fmt(r)}").exists()]
            gdir = C.WORK / "grams" / f"n{k}"
            used = {t: json.loads((gdir / f"{t}.json").read_text())["n_used"] for t in tasks}
            if ratios:
                gfiles = [safe_open(str(gdir / f"{t}.safetensors"), "pt") for t in tasks]
                theta0 = rows.theta0()
                out = regmean_merge(Experts(tasks), keys, gfiles, ratios)
                for r in ratios:
                    tau = {kk: out[r][kk] - theta0[kk] for kk in keys}
                    save_merged(n, method, f"n{k}_r{fmt(r)}", tau, "tau",
                                {**meta, "reduce_non_diagonal_ratio": r, "num_regmean_examples": k, "images_used": used,
                                 "stored_as": "theta_regmean - theta_0 (evaluated as theta_0 + 1.0 * tau)"})
        elif method == "fisher_merging":
            k = int(params["num_examples"])
            todo = [nf for nf in params["normalize"] if not merged_path(n, method, f"n{k}_norm{fmt(nf)}").exists()]
            if todo:
                fdir = C.WORK / "fisher" / f"n{k}"
                ffiles = [safe_open(str(fdir / f"{t}.safetensors"), "pt") for t in tasks]
                out, norms = fisher_merge(Experts(tasks), keys, ffiles, todo)
                for nf in todo:
                    save_merged(n, method, f"n{k}_norm{fmt(nf)}", out[nf], "theta",
                                {**meta, "num_fisher_examples": k, "normalize_fisher_weight": nf,
                                 "fisher_norms": None if norms is None else norms.tolist()})
        elif method == "simple_average":
            save_merged(n, method, "avg", simple_average(Experts(tasks), keys), "theta", meta)
        else:
            raise ValueError(method)
    print(f"MERGE_DONE {n} {method} {json.dumps(params)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
