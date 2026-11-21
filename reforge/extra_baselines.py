#!/usr/bin/env python3
"""Extra baselines (porting plan P7): TSV-M, Consensus TA / TIES, Model Breadcrumbs, LOT Merging, ACE-Merging, streamed.

Port of dataset100/fb/phase3/baselines/bl_methods.py (+ sweep_bl.py) to the merging benchmark's layout: task vectors
from tv/ and fine-tuned weights from the expert safetensors, key by key; one model on the GPU at a time (LOT); no
all-experts-in-RAM cache. Grids: grids/extra_baselines_grids.json (verbatim copy of fb/phase3/baselines/grids.json),
expanded and selected by baselines_jobs.py / aggregate.py exactly like the core methods. Numerics are bl_methods'
(and FusionBench's TaskSingularVectorMerging) op for op; tests/test_baselines_cpu.py compares every function with the
reference on small random tensors.

  tsv_m           fusion_bench compute_and_sum_svd_mem_reduction key by key (GPU) -> merged/<n>/tsv_m/tsv (tau, x alpha)
  consensus_<b>   tall_<b>: multi-task vector (b = ta: sum of the task vectors, torch.stack(...).sum(0); b = ties:
                  bl_methods.ties_merge, top-20 % dis-sum) -> merged/<n>/consensus_<b>/mtl; per task t and lambda in
                  {0.2, ..., 0.6} the TALL mask m_t = |theta_0 - theta_t| > |(theta_0 + tau_MTL) - theta_t| * lambda,
                  theta_0 + 1.0 * (tau_MTL * m_t) evaluated on task t's val subset (FBEvaluator, stage fb), first maximum
                  per task -> runs/<n>/tall_<b>/tall_lambdas.json (bl_methods.tall_select);
                  merge: counts = #tasks whose mask keeps a weight, tau = tau_MTL * (counts >= k) for every k
                  -> merged/<n>/consensus_<b>/k<k> (tau, x scaling_factor)                                 (CPU)
  breadcrumbs     sum over tasks (in order) of keep_top(remove_top(tau_t, gamma), beta), row-wise along the last dim
                  (bl_methods.breadcrumbs_tv, GPU) -> merged/<n>/breadcrumbs/keep<beta>_rm<gamma> (tau, x sf)
  lot             bl_methods.lot_opt_tv: 64 train exemplars per task, default_rng([0, crc32(FusionBench task name)])
                  .choice(n_train, 64, replace=False) (positions recorded), disjoint from val; features of
                  theta_0 + 1 * tau_t with the official hook mapping; T* = pinv(sum X^T X) sum X^T X tau^T (linear) /
                  Hadamard solution (LN) -> merged/<n>/lot/lot (tau, x sf) + merged/<n>/lot/exemplars.json
  ace_merging     ACE-Merging (Xu et al., CVPR 2026; official unravel-xu/ACE-Merging @89bfa62 ace_merging), data-free:
                  bl_methods.ace_tv streamed unit by unit (q/k/v_proj.weight of a layer = open_clip's fused in_proj_weight,
                  one 2-D unit; other 2-D keys alone; non-2-D keys -> mean of the task vectors), GPU fp32, tau = 0.3.
                  One job per eps computes every requested k_frac from one solve + one SVD per layer (the refinement is
                  the only k-dependent step; bitwise equal to separate official calls, tests/test_baselines_cpu.py D10)
                  -> merged/<n>/ace_merging/eps<eps>_k<k> (tau, x scaling_factor) + per-layer gamma / branch in the meta
Usage: extra_baselines.py <n> tsv_m|consensus_ta|consensus_ties|tall_consensus_ta|tall_consensus_ties|breadcrumbs|lot|ace_merging '<json>'
  consensus_<b> {"ks": [1, 2, 3, 5, 10]}   breadcrumbs {"top_k_keep": 0.1, "top_k_remove": 0.01}
  ace_merging {"eps": 1e-05, "k_fracs": [0.1, ..., 0.6]}   others {}
"""
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
from merge_job import Experts, StoreRows, load_merged, merged_path, save_merged, tsv_merge  # noqa: E402

TALL_LAMBDAS = (0.2, 0.3, 0.4, 0.5, 0.6)                      # paper App. A.2 / official construct_tall_mask
TIES_K = 20                                                     # consensus_ties.yaml ties_k
LOT_NUM, LOT_SEED = 64, 0                                       # grids.json lot "fixed"


# ----------------------------------------------------------------------------------------------- Consensus
def ta_mtl(rows, keys):
    """bl_methods.ta_merge: torch.stack([ft[k] - pre[k] for ft in fts]).sum(dim=0) (= the stacked tv rows)."""
    return {k: rows.get(k).sum(dim=0) for k in keys}


def ties_mtl(rows, keys, reset_thresh=TIES_K):
    """bl_methods.ties_merge(pre, fts, keys, reset_thresh), key by key from the tv rows."""
    K = reset_thresh / 100 if reset_thresh >= 1 else reset_thresh
    kth = []
    for t in range(rows.T):
        flat = torch.cat([rows.get(k, [t]).reshape(-1) for k in keys])
        d = flat.numel()
        kth.append(flat.abs().kthvalue(d - int(d * K)).values)
        del flat
    kth = torch.stack(kth)

    def trimmed(k):
        st = rows.get(k)
        thr = kth.view(-1, *([1] * (st.dim() - 1)))
        return st * (st.abs() >= thr)
    signs, total = {}, torch.zeros((), dtype=torch.float64)
    for k in keys:
        signs[k] = torch.sign(trimmed(k).sum(dim=0))
        total += signs[k].sum(dtype=torch.float64)
    majority = torch.sign(total).to(torch.float32)
    out = {}
    for k in keys:
        st, s = trimmed(k), signs[k]
        s[s == 0] = majority
        keep = torch.where(s.unsqueeze(0) > 0, st > 0, st < 0)
        out[k] = (st * keep).sum(dim=0)
    return out


def tall_mask(pre_k, ft_k, merged_k, lam):
    """bl_methods.tall_masks for one key: |theta_0 - theta_t| > |(theta_0 + tau_MTL) - theta_t| * lambda."""
    return (pre_k - ft_k).abs() > ((pre_k + merged_k) - ft_k).abs() * lam


def consensus_counts(theta0, experts, merged, lambdas, keys):
    """bl_methods.consensus_counts, key by key (experts.get(key) -> [theta_t[key]])."""
    cnt = {}
    for k in keys:
        c = torch.zeros(theta0[k].shape, dtype=torch.int32)
        for ft, lam in zip(experts.get(k), lambdas):
            c += tall_mask(theta0[k], ft, merged[k], lam)
        cnt[k] = c
    return cnt


def consensus_tv(merged, counts, prun_thre_k):
    return {k: merged[k] * (counts[k] >= prun_thre_k) for k in merged}


def select_lambdas(acc):
    """bl_methods.select_lambdas: first maximum over the lambda-ordered dict."""
    return {t: float(max(a, key=a.get)) for t, a in acc.items()}


# ----------------------------------------------------------------------------------------------- Breadcrumbs (verbatim)
def bc_mask_keep_top(tensor, top_k_keep):
    """official TaskVectorMiddleKeep.mask_keep_top (row-wise along the last dimension)."""
    if len(tensor.shape) == 0:
        return tensor
    top_k_int = int(tensor.shape[-1] * top_k_keep)
    _, idx = torch.topk(torch.abs(tensor), top_k_int)
    mask = torch.zeros(tensor.shape, device=tensor.device)
    mask.scatter_(len(tensor.shape) - 1, idx, 1)
    return mask * tensor


def bc_mask_remove_top(tensor, top_k_remove):
    """official TaskVectorMiddleKeep.mask_remove_top."""
    if len(tensor.shape) == 0:
        return tensor
    top_k_int = int(tensor.shape[-1] * top_k_remove)
    _, idx = torch.topk(torch.abs(tensor), top_k_int)
    mask = torch.ones(tensor.shape, device=tensor.device)
    mask.scatter_(len(tensor.shape) - 1, idx, 0.0)
    return mask * tensor


def breadcrumbs_tv(rows, keys, top_k_keep, top_k_remove, device="cuda"):
    """bl_methods.breadcrumbs_tv key by key: acc = v_1, acc = acc + v_t (Python sum order), v_t = keep(remove(tau_t))."""
    out = {}
    for k in keys:
        acc = None
        for tv in rows.get(k):
            v = bc_mask_keep_top(bc_mask_remove_top(tv.to(device), top_k_remove), top_k_keep)
            acc = v if acc is None else acc + v
        out[k] = acc.cpu()
    return out


# ----------------------------------------------------------------------------------------------- LOT (bl_methods mapping)
LOT_LN_FIRST_SAMPLE = ("pre_layrnorm",)
LOT_LN_CLS = ("layer_norm1", "layer_norm2")
LOT_LINEAR = ("q_proj", "k_proj", "v_proj", "fc1", "fc2")


def lot_kind(param_name):
    parts = param_name.split(".")
    if parts[-1] != "weight":
        return None
    mod = parts[-2]
    if mod in LOT_LN_FIRST_SAMPLE:
        return "ln_first"
    if mod in LOT_LN_CLS:
        return "ln_cls"
    if mod in LOT_LINEAR:
        return "linear"
    return None


@torch.no_grad()
def lot_features(model, x, device="cuda"):
    """bl_methods.lot_opt_tv's forward hooks for one task's model on its exemplars x -> {HF parameter name: X}:
    linear = the module input (all tokens, rows), on the device; LayerNorm = (output - bias) / weight of the first
    sample (ln_first) / of the CLS token (ln_cls), on the CPU. Shared by lot_tau and reweight_transfer.py (per-task
    LOT statistics of batches 5-6)."""
    params = dict(model.named_parameters())
    feats, hooks = {}, []
    for name in params:
        kind = lot_kind(name)
        if kind is None:
            continue
        mod = model.get_submodule(name.rsplit(".", 1)[0])

        def hook(m, inp, out, name=name, kind=kind):
            if kind == "linear":
                feats[name] = inp[0].detach().reshape(-1, inp[0].shape[-1])
            else:
                o = (out[0] if kind == "ln_first" else out[:, 0, :]).detach().cpu()
                o = o.reshape(-1, o.shape[-1])
                w, b = params[name].detach().cpu(), params[name[:-len("weight")] + "bias"].detach().cpu()
                feats[name] = (o - b) / w
        hooks.append(mod.register_forward_hook(hook))
    model(pixel_values=x.to(device))
    for h in hooks:
        h.remove()
    return feats


@torch.no_grad()
def lot_task_grams(theta0, rows, keys, t, load_model, x, device="cuda"):
    """Task t's summands of lot_tau's normal equations, {store key: G_t} on the CPU: linear G_t = X^T X (lot_tau's
    xtx; its xtt is X^T X tau_t^T = G_t tau_t^T), LayerNorm G_t = sum_rows X**2 (lot_tau's sq). Same model (theta_0 + 1 *
    tau_t), same hooks, same expressions as lot_tau, so sum_t G_t / sum_t G_t tau_t^T rebuild its T* (batches 5-6)."""
    pref = C.HF_PREFIX
    tv = {k: rows.get(k, [t])[0] for k in keys}
    model = load_model({pref + k: theta0[k] + 1 * tv[k] for k in keys})
    feats = lot_features(model, x, device)
    out = {}
    for name, X in feats.items():
        out[name[len(pref):]] = (X.T @ X).cpu() if lot_kind(name) == "linear" else torch.sum(X ** 2, dim=0)
    return out


@torch.no_grad()
def lot_tau(theta0, rows, keys, load_model, exemplars, device="cuda"):
    """bl_methods.lot_opt_tv, streamed. theta0: store-key state dict; rows: task vectors (rows.get(key[, [t]]));
    load_model(state with HF keys) -> CLIPVisionModel on `device` holding those weights (one at a time);
    exemplars[t]: pixel tensor [n, 3, H, W]. Returns T* (store keys)."""
    T = rows.T
    opt = {}
    for k in keys:                                                    # copy.deepcopy(sum(task_vectors)) / K
        v = rows.get(k)
        acc = v[0]
        for i in range(1, T):
            acc = acc + v[i]
        opt[k] = acc / T
    XTX, XTT = {}, {}
    pref = C.HF_PREFIX
    for t in range(T):
        tv = {k: rows.get(k, [t])[0] for k in keys}
        model = load_model({pref + k: theta0[k] + 1 * tv[k] for k in keys})     # tv.apply_to(pretrained, 1)
        feats = lot_features(model, exemplars[t], device)
        for name, X in feats.items():
            Tn = tv[name[len(pref):]]
            if lot_kind(name) == "linear":
                xtx = X.T @ X
                XTX[name] = XTX[name] + xtx if name in XTX else xtx
                xtt = X.T @ X @ Tn.to(device).T
                XTT[name] = XTT[name] + xtt if name in XTT else xtt
            else:
                sq = torch.sum(X ** 2, dim=0)
                XTT[name] = XTT[name] + sq * Tn if name in XTT else sq * Tn
                XTX[name] = XTX[name] + sq if name in XTX else sq
        del model, feats
    for name in XTX:
        k = name[len(pref):]
        if lot_kind(name) == "linear":
            opt[k] = (torch.linalg.pinv(XTX[name]) @ XTT[name]).T.cpu()
        else:
            den = torch.where(XTX[name] == 0, torch.tensor(1e-10), XTX[name])
            opt[k] = XTT[name] / den
    return opt


def lot_positions(task, n_train, num=LOT_NUM, seed=LOT_SEED):
    """bl_methods.lot_exemplars' draw: default_rng([seed, crc32(<FusionBench model name>)]).choice(n, num, False)."""
    rng = np.random.default_rng([seed, zlib.crc32(C.fb_name(task).encode())])
    return rng.choice(n_train, size=num, replace=False)


def lot_exemplars(task, num=LOT_NUM, seed=LOT_SEED):
    from common import SPLITS_DIR, Processed, processor
    from grams_job import TrainSubset, n_train
    name = C.data_name(task)
    pos = lot_positions(task, n_train(name), num, seed)
    sub = TrainSubset(name, pos)
    sdir = SPLITS_DIR / name
    rep = json.loads((sdir / "report.json").read_text())
    if rep["val_rows_from"] == "train":
        val = {tuple(r) for r in np.load(sdir / "val.npy").tolist()}
        assert not val & {tuple(r) for r in sub.rows.tolist()}, name
    ds = Processed(sub, processor())
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    return x, {"split": "train", "source": f"splits/{name}/train.npy", "positions": pos.tolist(),
               "train_npy_rows": sub.rows.tolist()}


# ----------------------------------------------------------------------------------------------- ACE-Merging
# Port of bl_methods.ace_layer / ace_units / ace_tv (dataset100/fb/phase3/baselines, verified bitwise against the official
# MergeStrategy.ace_merging + apply_to_model on random tensors and on real B/32 experts, tests/test_ace.py there).
ACE_TAU = 0.3                                                 # paper Sec. 5.1 / official `flag = gamma > 0.3`
ACE_QKV = ("q_proj", "k_proj", "v_proj")


@torch.no_grad()
def ace_layer_multi(task_vectors, eps, k_fracs, tau=ACE_TAU, device="cuda"):
    """Official ace_merging loop body for ONE 2-D layer (statement for statement as bl_methods.ace_layer) for several
    k_frac at once: everything up to the SVD does not depend on k_frac; per k the official
    `merging_vector = W_0; merging_vector += sigma_iso * (U_k @ V_k.T)` is evaluated as W_0 + sigma_iso * (U_k @ V_k.T)
    (same IEEE operations). Returns ({k_frac: merged on device}, gamma, flag)."""
    task_vectors = [v.to(device=device, dtype=torch.float32) for v in task_vectors]
    T = len(task_vectors)
    _, in_dim = task_vectors[0].shape

    traces = torch.tensor([torch.trace(W_t.T @ W_t).item() for W_t in task_vectors])
    log_traces = torch.log(traces + 1e-12)

    gamma = torch.var(log_traces) / (torch.mean(log_traces).pow(2) + 1e-12)
    flag = gamma > tau
    avg_trace = traces.mean().item()

    Sigmas = []
    WSigma_sum = torch.zeros_like(task_vectors[0], device=device)
    Sigma_sum = torch.zeros((in_dim, in_dim), device=device)

    for W_t in task_vectors:
        W_t = W_t - W_t.mean(dim=0, keepdim=True)
        Sigma_raw = W_t.T @ W_t
        tr = torch.trace(Sigma_raw) + 1e-12

        if flag:
            Sigma_t = Sigma_raw / tr
            eps_t = eps / tr
        else:
            Sigma_t = Sigma_raw
            eps_t = eps

        Sigmas.append(Sigma_t)
        Sigma_t = Sigma_t + eps_t * torch.eye(in_dim, device=device)

        WSigma_sum += W_t @ Sigma_t
        Sigma_sum += Sigma_t

    C_agg = torch.mean(sum(Sigmas), dim=0, keepdim=True)

    if flag:
        C_agg = C_agg / (avg_trace + 1e-12)
    A = Sigma_sum + C_agg
    B = WSigma_sum

    try:
        A_inv = torch.linalg.inv(A)
    except RuntimeError:
        A_inv = torch.linalg.pinv(A)
    W_0 = B @ A_inv
    if not flag:
        return {k: W_0 for k in k_fracs}, float(gamma), bool(flag)
    Sigma_mean = Sigma_sum / T
    Delta_Res = torch.zeros_like(task_vectors[0], device=device)
    for W_t, S_t in zip(task_vectors, Sigmas):
        Delta_Res += W_t @ (S_t - Sigma_mean)

    Delta_Fused = Delta_Res + W_0
    U, S, Vh = torch.linalg.svd(Delta_Fused, full_matrices=False)
    out = {}
    for k_frac in k_fracs:
        r = S.numel()
        k = int(r * k_frac)
        S_fused_k = S[:k]
        sigma_iso = S_fused_k.mean()

        U_k = U[:, :k]
        V_k = Vh[:k, :].T
        out[k_frac] = W_0 + sigma_iso * (U_k @ V_k.T)
    return out, float(gamma), bool(flag)


def ace_units(keys):
    """bl_methods.ace_units: (q, k, v)_proj.weight of a layer = one unit (open_clip in_proj_weight), other keys alone."""
    keys, units, seen = list(keys), [], set()
    for k in keys:
        if k in seen:
            continue
        parts = k.split(".")
        if parts[-1] == "weight" and parts[-2] in ACE_QKV:
            pre = ".".join(parts[:-2])
            u = tuple(f"{pre}.{m}.weight" for m in ACE_QKV)
            assert all(x in keys for x in u), u
        else:
            u = (k,)
        units.append(u)
        seen.update(u)
    return units


@torch.no_grad()
def ace_tvs(rows, keys, eps, k_fracs, tau=ACE_TAU, device="cuda"):
    """bl_methods.ace_tv for several k_frac, streamed unit by unit from the tv rows. -> ({k_frac: tau (CPU)}, info)."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False             # fp32 as the official code (PyTorch default)
    try:
        out, info = {k: {} for k in k_fracs}, {}
        for u in ace_units(keys):
            st = [rows.get(k) for k in u]                      # [T, ...] per key
            sizes = [s.shape[1] if s.dim() > 1 else None for s in st]
            tvs = [torch.cat([s[t] for s in st], 0) for t in range(rows.T)]
            del st
            if tvs[0].ndim != 2:                              # official is_1d_layer branch (1-D, 4-D conv)
                assert len(u) == 1
                m = torch.mean(torch.stack([v.to(device) for v in tvs]), dim=0).cpu()
                for k in k_fracs:
                    out[k][u[0]] = m
                continue
            ms, g, f = ace_layer_multi(tvs, eps, k_fracs, tau, device)
            info[u[0] if len(u) == 1 else u[0].replace("q_proj.weight", "in_proj(qkv).weight")] = \
                {"gamma": g, "flag": f, "shape": list(ms[k_fracs[0]].shape)}
            for k in k_fracs:
                m = ms[k].cpu()                               # blocking copy
                for key, part in zip(u, torch.split(m, sizes, 0)):
                    out[k][key] = part.contiguous()
            del tvs, ms
        return out, info
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


# ----------------------------------------------------------------------------------------------- jobs
def _model_loader(device):
    from common import vision_model
    m = vision_model(device)

    def load(sd_hf):
        m.load_state_dict(sd_hf)
        return m
    return load


def cmd_tall(n, base, rows, keys, tasks):
    """bl_methods.tall_select, resumable per (task, lambda): runs/<n>/tall_<base>/tall_lambdas.json."""
    from common import FBEvaluator
    out = C.RUNS / n / f"tall_{base}" / "tall_lambdas.json"
    part = out.with_name("partial.json")
    if out.exists():
        print("exists", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    mdir = f"consensus_{base}"
    if not merged_path(n, mdir, "mtl").exists():
        mtl = ta_mtl(rows, keys) if base == "ta" else ties_mtl(rows, keys)
        save_merged(n, mdir, "mtl", mtl, "tau", {"set": n, "base": base, "ties_k": TIES_K, "tasks": tasks})
    merged = load_merged(n, mdir, "mtl")[0]
    theta0 = rows.theta0()
    ev = FBEvaluator(C.DEVICE)
    load = _model_loader(C.DEVICE)
    acc = json.loads(part.read_text()) if part.exists() else {"val_acc": {}, "mask_density": {}}
    experts = Experts(tasks)
    for ti, t in enumerate(tasks):
        fb = C.fb_name(t)
        a, fr = acc["val_acc"].setdefault(fb, {}), acc["mask_density"].setdefault(fb, {})
        if all(str(lam) in a for lam in TALL_LAMBDAS):
            continue
        ft = {k: experts.files[ti].get_tensor(C.HF_PREFIX + k).float() for k in keys}
        for lam in TALL_LAMBDAS:
            if str(lam) in a:
                continue
            m = {k: tall_mask(theta0[k], ft[k], merged[k], lam) for k in keys}
            fr[str(lam)] = float(sum(m[k].sum().item() for k in keys) / sum(m[k].numel() for k in keys))
            model = load({C.HF_PREFIX + k: theta0[k] + 1.0 * (merged[k] * m[k]) for k in keys})
            a[str(lam)] = ev.evaluate(model, [t], "val")[fb]["accuracy"]
            print(f"[tall {base}] lambda {lam} {t}: val {a[str(lam)]:.4f} (mask density {fr[str(lam)]:.4f})", flush=True)
        acc["val_acc"][fb] = {str(lam): a[str(lam)] for lam in TALL_LAMBDAS}      # increasing-lambda order
        part.write_text(json.dumps(acc))
    names = [C.fb_name(t) for t in tasks]
    va = {t: acc["val_acc"][t] for t in names}
    rep = {"variant": C.VARIANT, "base": base, "ties_k": TIES_K, "tasks": names, "lambdas": list(TALL_LAMBDAS),
           "val_acc": va, "mask_density": {t: acc["mask_density"][t] for t in names}, "selected": select_lambdas(va),
           "selection": "per task: argmax over lambda of that task's accuracy on its <=1000-image val subset"}
    out.write_text(json.dumps(rep, indent=1))
    print("selected lambdas", rep["selected"], flush=True)


def main(n, what, params):
    from common import precision, task_sets
    n = str(n)
    tasks = task_sets()[n]
    rows = StoreRows(tasks)
    keys = rows.keys
    t0 = time.time()
    meta = {"set": n, "method": what, "params": params, "tasks": tasks, "backbone": C.BACKBONE, "model_id": C.MODEL_ID,
            "torch": torch.__version__}
    with precision("fb"):
        if what == "tsv_m":
            save_merged(n, "tsv_m", "tsv", tsv_merge(rows, keys, C.DEVICE), "tau", meta)
        elif what.startswith("tall_consensus_"):
            cmd_tall(n, what[len("tall_consensus_"):], rows, keys, tasks)
        elif what in ("consensus_ta", "consensus_ties"):
            base = what[len("consensus_"):]
            sel = json.loads((C.RUNS / n / f"tall_{base}" / "tall_lambdas.json").read_text())
            assert sel["tasks"] == [C.fb_name(t) for t in tasks] and sel["base"] == base
            lambdas = [sel["selected"][C.fb_name(t)] for t in tasks]
            merged = load_merged(n, what, "mtl")[0]
            counts = consensus_counts(rows.theta0(), Experts(tasks), merged, lambdas, keys)
            for k in params["ks"]:
                save_merged(n, what, f"k{k}", consensus_tv(merged, counts, k), "tau",
                            {**meta, "prun_thre_k": k, "tall_lambdas": dict(zip(tasks, lambdas))})
        elif what == "breadcrumbs":
            kb, kr = params["top_k_keep"], params["top_k_remove"]
            from merge_job import fmt
            save_merged(n, "breadcrumbs", f"keep{fmt(kb)}_rm{fmt(kr)}", breadcrumbs_tv(rows, keys, kb, kr, C.DEVICE), "tau", meta)
        elif what == "lot":
            ex, rec = [], {}
            for t in tasks:
                x, r = lot_exemplars(t)
                ex.append(x)
                rec[C.fb_name(t)] = r
                print(f"[lot] exemplars {t}: {len(r['positions'])} train images", flush=True)
            rec = {"num_exemplars": LOT_NUM, "seed": LOT_SEED, "tasks": rec}
            opt = lot_tau(rows.theta0(), rows, keys, _model_loader(C.DEVICE), ex, C.DEVICE)
            p = save_merged(n, "lot", "lot", opt, "tau", {**meta, "num_exemplars": LOT_NUM, "exemplar_seed": LOT_SEED})
            (p.parent / "exemplars.json").write_text(json.dumps(rec, indent=1))
        elif what == "ace_merging":
            from merge_job import fmt
            eps, kf = float(params["eps"]), [float(k) for k in params["k_fracs"]]
            tvs, info = ace_tvs(rows, keys, eps, kf, ACE_TAU, C.DEVICE)
            nflag = sum(v["flag"] for v in info.values())
            print(f"[ace] eps {eps}: {nflag}/{len(info)} closed-form layers with gamma > {ACE_TAU}", flush=True)
            for k in kf:
                save_merged(n, "ace_merging", f"eps{fmt(eps)}_k{fmt(k)}", tvs[k], "tau",
                            {**meta, "eps": eps, "k_frac": k, "tau": ACE_TAU, "layers": info, "n_flagged": nflag})
        else:
            raise ValueError(what)
    print(f"EXTRA_DONE {n} {what} {json.dumps(params)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
