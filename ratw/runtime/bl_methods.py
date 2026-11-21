"""Three model-merging baselines that FusionBench 0.2.33 does not ship, ported to FusionBench's HF CLIPVisionModel
(2026-09-30). TSV-M is FusionBench's own `fusion_bench.method.TaskSingularVectorMerging` (used unmodified).

  ConsensusMerging   Consensus TA / Consensus TIES (Wang et al., ICML 2024, arXiv 2405.07813), ported from the official
                     code github.com/nik-dim/tall_masks @3b1b2ee (src/eval/aggregation.py, src/utils/tallmask_utils.py,
                     src/utils/ties_utils.py, src/utils/utils.py::topk_values_mask). Single merged model; the per-task
                     TALL masks are only used to build the consensus mask (their lambda_t is picked per task on val,
                     `tall_select`, as in the paper / official find_optimal_mask).
  BreadcrumbsMerging Model Breadcrumbs (Davari & Belilovsky, ECCV 2024, arXiv 2312.06795), ported from the official code
                     github.com/rezazzr/breadcrumbs @f89fc66 (src/task_vectors.py::TaskVectorMiddleKeep, remove_first=True).
  LOTMerging         LOT Merging (Sun et al., NeurIPS 2025, arXiv 2505.23859), ported from the official code
                     github.com/SunWenJu123/model-merging @ab87731 (methods/lot_merging_utils.py::lot_mergingv2, main_lot.py).
  ACEMerging         ACE-Merging (Xu et al., CVPR 2026, arXiv 2603.02945), ported from the official code
                     github.com/unravel-xu/ACE-Merging @89bfa62 (src/merge/strategy.py::MergeStrategy.ace_merging,
                     src/steps/step3.py, utils/common.py::apply_to_model); added 2026-10-01. Data-free.

Everything works on the floating-point entries of the HF state dict (vision tower only, as every FusionBench method
here). The pure functions (`ta_merge`, `ties_merge`, `tall_masks`, `consensus_tv`, `breadcrumbs_tv`, `lot_opt_tv`,
`ace_layer` / `ace_tv`) are
what tests/test_unit.py compares against verbatim copies of the official functions.

Within one process the expensive, hyper-parameter-independent part of a merge is cached (`_CACHE`): the fine-tuned
state dicts, Consensus's merged vector and mask counts, Breadcrumbs' masked sum, LOT's T*; a grid point then only costs
the final `theta_0 + scale * tau` and the evaluation. tests/smoke.py checks that a cached and an uncached merge are
bitwise identical.
"""
import ctypes
import gc
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FB_DIR = HERE                                      # .../dataset100/fb
sys.path.insert(0, str(FB_DIR))
import ds100_fb  # noqa: E402

from fusion_bench import BaseAlgorithm  # noqa: E402
from fusion_bench.mixins import auto_register_config  # noqa: E402

_CACHE = {}
RECORD_DIR = None          # sweep_bl.py sets this to the run's output folder (LOT writes exemplars.json there)
TALL_LAMBDAS = (0.2, 0.3, 0.4, 0.5, 0.6)                      # paper App. A.2 / official construct_tall_mask
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cache_get(key, make, keep_prefix=None):
    """One live entry per prefix (bounded host memory): computing a new entry drops older ones with the same prefix."""
    if key not in _CACHE:
        for k in [k for k in _CACHE if k[0] == key[0]]:
            del _CACHE[k]
        _CACHE[key] = make()
    return _CACHE[key]


def trim():
    """Give freed heap memory back to the OS (the data loaders leave a fragmented heap behind)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def raw_loader(modelpool):
    """modelpool.load_model without fb/sweep.py's in-memory model cache (load_states keeps its own single copy)."""
    f = modelpool.load_model
    code = getattr(f, "__code__", None)
    if code is not None and f.__closure__ and "load" in code.co_freevars and "cache" in code.co_freevars:
        return f.__closure__[code.co_freevars.index("load")].cell_contents
    return f


def float_keys(sd):
    return [k for k, v in sd.items() if v.is_floating_point()]


def load_states(modelpool):
    """(pretrained state dict, [fine-tuned state dicts in modelpool.model_names order]); CPU fp32, cached."""
    names = tuple(modelpool.model_names)

    def make():
        load = raw_loader(modelpool)
        pre = {k: v.detach().clone() for k, v in modelpool.load_pretrained_model().state_dict().items()}
        fts = []
        for n in names:
            m = load(n)
            fts.append({k: v.detach().clone() for k, v in m.state_dict().items()})
            del m
        trim()
        return pre, fts
    return _cache_get(("states", names), make)


def build_model(modelpool, state):
    model = modelpool.load_pretrained_model()
    model.load_state_dict(state)
    return model


def apply_tv(pre, tv, scale):
    """official apply_to: theta_0[key] + scaling_coef * vector[key] (non-float entries copied from theta_0)."""
    return {k: (pre[k] + scale * tv[k]) if k in tv else pre[k].clone() for k in pre}


# ----------------------------------------------------------------------------------------------- Consensus merging
def ta_merge(pre, fts, keys):
    """official 'sum' (k=100, i.e. no top-k): tv_flat_checks.sum(dim=0)."""
    return {k: torch.stack([ft[k] - pre[k] for ft in fts]).sum(dim=0) for k in keys}


def ties_merge(pre, fts, keys, reset_thresh=20):
    """official ties_merging(tv_flat_checks, reset_thresh=20, merge_func='dis-sum'), evaluated key by key:
    per-task magnitude threshold over the task's whole flattened vector (topk_values_mask), sign = sign of the sum of the
    trimmed vectors with zeros set to the global majority sign (resolve_zero_signs), disjoint sum."""
    K = reset_thresh / 100 if reset_thresh >= 1 else reset_thresh
    kth = []
    for ft in fts:
        flat = torch.cat([(ft[k] - pre[k]).reshape(-1) for k in keys])
        d = flat.numel()
        kth.append(flat.abs().kthvalue(d - int(d * K)).values)
        del flat
    kth = torch.stack(kth)

    def trimmed(k):
        st = torch.stack([ft[k] - pre[k] for ft in fts])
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


def tall_masks(pre, ft, merged, lam, keys):
    """official generate_task_masks: |theta_0 - theta_t| > |(theta_0 + tau_MTL) - theta_t| * lambda."""
    return {k: (pre[k] - ft[k]).abs() > ((pre[k] + merged[k]) - ft[k]).abs() * lam for k in keys}


def consensus_counts(pre, fts, merged, lambdas, keys):
    """number of tasks whose TALL mask (at that task's lambda) selects each weight."""
    cnt = {k: torch.zeros(pre[k].shape, dtype=torch.int32) for k in keys}
    for ft, lam in zip(fts, lambdas):
        m = tall_masks(pre, ft, merged, lam, keys)
        for k in keys:
            cnt[k] += m[k]
    return cnt


def consensus_tv(merged, counts, prun_thre_k):
    """official: merged_tv * (count >= prun_thre_k)."""
    return {k: merged[k] * (counts[k] >= prun_thre_k) for k in merged}


def multitask_vector(pre, fts, keys, base, ties_k):
    if base == "ta":
        return ta_merge(pre, fts, keys)
    if base == "ties":
        return ties_merge(pre, fts, keys, reset_thresh=ties_k)
    raise ValueError(base)


def tall_file(n, base, variant=None):
    return HERE / "runs" / (variant or ds100_fb.VARIANT) / str(n) / f"tall_{base}" / "tall_lambdas.json"


@auto_register_config
class ConsensusMerging(BaseAlgorithm):
    """theta = theta_0 + scaling_factor * (tau_MTL * 1{#tasks whose TALL mask keeps the weight >= prun_thre_k}),
    tau_MTL = Task Arithmetic sum (base='ta') or TIES top-20% dis-sum (base='ties'), as in the official code."""

    def __init__(self, base: str = "ta", prun_thre_k: int = 2, scaling_factor: float = 0.3, ties_k: int = 20, **kwargs):
        super().__init__(**kwargs)

    @torch.no_grad()
    def run(self, modelpool):
        trim()
        pre, fts = load_states(modelpool)
        names = tuple(modelpool.model_names)
        keys = float_keys(pre)
        f = tall_file(len(names), self.base)
        sel = json.loads(f.read_text())
        assert sel["tasks"] == list(names) and sel["variant"] == ds100_fb.VARIANT and sel["base"] == self.base, f
        lambdas = [sel["selected"][t] for t in names]
        merged = _cache_get(("cons_merged", names, self.base, self.ties_k),
                            lambda: multitask_vector(pre, fts, keys, self.base, self.ties_k))
        counts = _cache_get(("cons_counts", names, self.base, self.ties_k, tuple(lambdas)),
                            lambda: consensus_counts(pre, fts, merged, lambdas, keys))
        tv = consensus_tv(merged, counts, self.prun_thre_k)
        return build_model(modelpool, apply_tv(pre, tv, self.scaling_factor))


def select_lambdas(acc):
    """acc[task][str(lambda)] in increasing-lambda order -> {task: best lambda}; first maximum wins (official)."""
    return {t: float(max(a, key=a.get)) for t, a in acc.items()}


@torch.no_grad()
def tall_select(modelpool, base, eval_task, ties_k=20, lambdas=TALL_LAMBDAS):
    """Per-task lambda_t for the TALL masks (paper App. A.2; official find_optimal_mask): for every lambda and task t,
    evaluate theta_0 + 1.0 * (tau_MTL * m_t(lambda)) on task t's val split; keep the best lambda per task (ties -> the
    first, i.e. smallest, lambda, as Python's max over the lambda-ordered dict in the official code)."""
    pre, fts = load_states(modelpool)
    names = list(modelpool.model_names)
    keys = float_keys(pre)
    merged = multitask_vector(pre, fts, keys, base, ties_k)
    acc, frac = {t: {} for t in names}, {t: {} for t in names}
    for lam in lambdas:
        for t, ft in zip(names, fts):
            m = tall_masks(pre, ft, merged, lam, keys)
            frac[t][str(lam)] = float(sum(m[k].sum().item() for k in keys) / sum(m[k].numel() for k in keys))
            model = build_model(modelpool, apply_tv(pre, {k: merged[k] * m[k] for k in keys}, 1.0))
            acc[t][str(lam)] = eval_task(model, t)
            del model, m
            print(f"[tall {base}] lambda {lam} {t}: val {acc[t][str(lam)]:.4f} (mask density {frac[t][str(lam)]:.4f})", flush=True)
    selected = select_lambdas(acc)
    return {"variant": ds100_fb.VARIANT, "base": base, "ties_k": ties_k, "tasks": names, "lambdas": list(lambdas),
            "val_acc": acc, "mask_density": frac, "selected": selected,
            "selection": "per task: argmax over lambda of that task's accuracy on its <=1000-image val subset"}


# ----------------------------------------------------------------------------------------------- Model Breadcrumbs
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


def breadcrumbs_tv(pre, fts, keys, top_k_keep, top_k_remove, device=DEVICE):
    """sum over tasks (in order, as Python's sum() over TaskVectors) of keep_top(remove_top(tau_t, gamma), beta)."""
    acc = None
    for ft in fts:
        v = {k: bc_mask_keep_top(bc_mask_remove_top((ft[k] - pre[k]).to(device), top_k_remove), top_k_keep) for k in keys}
        acc = v if acc is None else {k: acc[k] + v[k] for k in keys}
    return {k: acc[k].cpu() for k in keys}


@auto_register_config
class BreadcrumbsMerging(BaseAlgorithm):
    """theta = theta_0 + scaling_factor * sum_t m_t * tau_t; m_t drops, per row of every tensor (last dimension), the
    top `top_k_remove` fraction of |tau_t| (outliers) and then keeps the top `top_k_keep` fraction of what remains
    (paper: beta = 1 - top_k_keep masked from the bottom, gamma = 1 - top_k_remove kept from the top)."""

    def __init__(self, top_k_keep: float = 0.1, top_k_remove: float = 0.01, scaling_factor: float = 0.3, **kwargs):
        super().__init__(**kwargs)

    @torch.no_grad()
    def run(self, modelpool):
        trim()
        pre, fts = load_states(modelpool)
        names = tuple(modelpool.model_names)
        tv = _cache_get(("bc", names, self.top_k_keep, self.top_k_remove),
                        lambda: breadcrumbs_tv(pre, fts, float_keys(pre), self.top_k_keep, self.top_k_remove))
        return build_model(modelpool, apply_tv(pre, tv, self.scaling_factor))


# ----------------------------------------------------------------------------------------------- LOT Merging
# Official lot_mergingv2 on open_clip 2.x (task_vectors checkpoints): hooks on every parameter except class_embedding,
# conv1, positional_embedding, proj, 1-D tensors and biases; LayerNorm weights (except ln_post) get the Hadamard
# solution, the rest the matrix solution. Mapped to HF CLIP exactly as the official code behaves there:
#  * ln_pre runs in NLD layout, so the hook's output[0] is the FIRST exemplar's 50 tokens   -> pre_layrnorm: out[0]
#  * ln_1 / ln_2 run in LND layout, so output[0] is token 0 (CLS) of every exemplar          -> layer_norm1/2: out[:, 0]
#  * attn.in_proj_weight (fused q,k,v) is hooked on nn.MultiheadAttention: input[0] = ln_1 output, all tokens
#    -> q_proj / k_proj / v_proj, each solved with that same X (the matrix solution separates by output rows)
#  * attn.out_proj.weight: nn.MultiheadAttention never calls its out_proj module, the hook never fires and the
#    official code keeps the plain mean of the task vectors                                  -> out_proj: mean
#  * mlp.c_fc / mlp.c_proj: inputs over all tokens                                           -> fc1 / fc2
#  * everything else (embeddings, post_layernorm, all biases): mean of the task vectors.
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
def lot_opt_tv(pre, fts, make_model, exemplars, device=DEVICE):
    """official lot_mergingv2. pre / fts: state dicts; make_model(state) -> CLIPVisionModel; exemplars[t]: pixel tensor
    [n, 3, H, W] of task t's exemplars (one forward pass, as the official single truncated batch). Returns T*."""
    keys = float_keys(pre)
    tvs = [{k: ft[k] - pre[k] for k in keys} for ft in fts]            # TaskVector (int64/uint8 entries skipped)
    opt = None
    for tv in tvs:                                                    # copy.deepcopy(sum(task_vectors))
        opt = dict(tv) if opt is None else {k: opt[k] + tv[k] for k in keys}
    K = len(tvs)
    opt = {k: v / K for k, v in opt.items()}                          # 'tackle the bias': mean everywhere first
    XTX, XTT = {}, {}
    for t, tv in enumerate(tvs):
        model = make_model(apply_tv(pre, tv, 1)).to(device).eval()    # tv.apply_to(pretrained, scaling_coef=1)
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
        model(pixel_values=exemplars[t].to(device))
        for h in hooks:
            h.remove()
        for name, X in feats.items():
            T = tv[name]
            if lot_kind(name) == "linear":
                xtx = X.T @ X
                XTX[name] = XTX[name] + xtx if name in XTX else xtx
                xtt = X.T @ X @ T.to(device).T
                XTT[name] = XTT[name] + xtt if name in XTT else xtt
            else:
                sq = torch.sum(X ** 2, dim=0)
                XTT[name] = XTT[name] + sq * T if name in XTT else sq * T
                XTX[name] = XTX[name] + sq if name in XTX else sq
        del model, feats
    for name in XTX:
        if lot_kind(name) == "linear":
            opt[name] = (torch.linalg.pinv(XTX[name]) @ XTT[name]).T.cpu()
        else:
            den = torch.where(XTX[name] == 0, torch.tensor(1e-10), XTX[name])
            opt[name] = XTT[name] / den
    return opt


def lot_exemplars(modelpool, task, num, seed):
    """`num` exemplars of `task` drawn without replacement (fixed per (seed, task)) from OUR TRAIN split only, through
    the same CLIP processor FusionBench's data-assisted methods use. Returns (pixel tensor, record)."""
    from fusion_bench.dataset.image_dataset import ImageClassificationDataset
    ds = modelpool.load_train_dataset(task)
    assert isinstance(ds, ds100_fb.Ds100Split) and ds.split == "train", (task, type(ds))
    name = ds100_fb.data_name(task)
    sdir = ds100_fb.ROOT / "splits" / name
    rows = np.load(sdir / "train.npy")
    assert len(rows) == len(ds), (task, len(rows), len(ds))
    rng = np.random.default_rng([seed, zlib.crc32(task.encode())])
    pos = rng.choice(len(ds), size=num, replace=False)
    picked = rows[pos]
    rep = json.loads((sdir / "report.json").read_text())
    if rep["val_rows_from"] == "train":                              # val carved from the same source rows: disjoint?
        val = {tuple(r) for r in np.load(sdir / "val.npy").tolist()}
        assert not val & {tuple(r) for r in picked.tolist()}, task
    cds = ImageClassificationDataset(ds, modelpool.load_processor())
    x = torch.stack([cds[int(p)][0] for p in pos])
    del cds, ds
    trim()
    return x, {"split": "train", "source": f"splits/{name}/train.npy", "positions": pos.tolist(),
               "train_npy_rows": picked.tolist()}


def _write_record(rec):
    if RECORD_DIR is None:
        return
    f = Path(RECORD_DIR) / "exemplars.json"
    if f.exists():
        old = json.loads(f.read_text())
        assert old == rec, f"exemplar record differs from {f}"
        return
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.rename(f)


@auto_register_config
class LOTMerging(BaseAlgorithm):
    """theta = theta_0 + scaling_factor * T*, T* = layer-wise feature-drift minimiser over `num_exemplars` train images
    per task (official defaults: 64 exemplars, scaling 1.2 for ViT-B/32)."""

    def __init__(self, scaling_factor: float = 1.2, num_exemplars: int = 64, exemplar_seed: int = 0, **kwargs):
        super().__init__(**kwargs)

    @torch.no_grad()
    def run(self, modelpool):
        trim()
        pre, fts = load_states(modelpool)
        names = tuple(modelpool.model_names)

        def make():
            ex, rec = [], {}
            for t in names:
                x, r = lot_exemplars(modelpool, t, self.num_exemplars, self.exemplar_seed)
                ex.append(x)
                rec[t] = r
                print(f"[lot] exemplars {t}: {len(r['positions'])} train images", flush=True)
            rec = {"num_exemplars": self.num_exemplars, "seed": self.exemplar_seed, "tasks": rec}
            opt = lot_opt_tv(pre, fts, lambda s: build_model(modelpool, s), ex)
            return opt, rec
        opt, rec = _cache_get(("lot", names, self.num_exemplars, self.exemplar_seed), make)
        _write_record(rec)
        return build_model(modelpool, apply_tv(pre, opt, self.scaling_factor))


# ----------------------------------------------------------------------------------------------- ACE-Merging
# Official code: unravel-xu/ACE-Merging @89bfa62, MergeStrategy.ace_merging(eps=1e-2, k_frac=0.3) (gamma threshold 0.3
# hard-coded), then apply_to_model: theta = theta_0 + scaling_coefficient * merged (config.merge.scaling_coefficient,
# 1.0 for "ace"). For ViT the task vectors are taken over open_clip's ImageEncoder.named_parameters(); a parameter gets
# the closed form iff it is 2-D (and not text_projection), every other parameter gets the plain mean of the task vectors.
# Mapped to FusionBench's HF CLIPVisionModel exactly as open_clip lays the parameters out:
#  * attn.in_proj_weight [3d, d] is ONE matrix = cat(q_proj, k_proj, v_proj) along the output dim -> the three HF
#    weights are stacked, solved as one 2-D layer (one gamma, one centering over all 3d rows, one Gram, one SVD), and
#    split back; in_proj_bias (1-D) -> mean, i.e. the mean of each of q/k/v_proj.bias
#  * attn.out_proj.weight, mlp.c_fc.weight, mlp.c_proj.weight -> out_proj / fc1 / fc2 .weight (same [out, in] layout)
#  * visual.positional_embedding [50, d] -> embeddings.position_embedding.weight (same layout, 2-D: closed form)
#  * conv1.weight (4-D), class_embedding, every LayerNorm weight/bias, every bias -> mean of the task vectors
#  * visual.proj is not part of FusionBench's CLIPVisionModel (visual_projection stays pretrained for every method).
ACE_TAU = 0.3                                                 # paper Sec. 5.1 / official `flag = gamma > 0.3`
ACE_QKV = ("q_proj", "k_proj", "v_proj")


@torch.no_grad()
def ace_layer(task_vectors, eps, k_frac, tau=ACE_TAU, device=DEVICE):
    """Official ace_merging loop body for ONE 2-D layer, statement for statement (fp32, on `device` as the official
    pipeline loads its task vectors to config.device). task_vectors: list of [d_out, d_in] tensors.
    Returns (merged task vector on `device`, gamma (float), flag (bool))."""
    task_vectors = [v.to(device=device, dtype=torch.float32) for v in task_vectors]
    T = len(task_vectors)
    _, in_dim = task_vectors[0].shape

    traces = torch.tensor([torch.trace(W_t.T @ W_t).item() for W_t in task_vectors])   # ||dW_t||_F^2, uncentered
    log_traces = torch.log(traces + 1e-12)

    gamma = torch.var(log_traces) / (torch.mean(log_traces).pow(2) + 1e-12)            # torch.var: unbiased (T-1)
    flag = gamma > tau
    avg_trace = traces.mean().item()

    Sigmas = []
    WSigma_sum = torch.zeros_like(task_vectors[0], device=device)
    Sigma_sum = torch.zeros((in_dim, in_dim), device=device)

    for W_t in task_vectors:
        W_t = W_t - W_t.mean(dim=0, keepdim=True)            # centre over the output rows (Eq. 5)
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

        WSigma_sum += W_t @ Sigma_t                           # centred W_t in the numerator (Eq. 14)
        Sigma_sum += Sigma_t

    C_agg = torch.mean(sum(Sigmas), dim=0, keepdim=True)     # [1, d_in] row, broadcast over rows (Eq. 11)

    if flag:
        C_agg = C_agg / (avg_trace + 1e-12)
    A = Sigma_sum + C_agg
    B = WSigma_sum

    try:
        A_inv = torch.linalg.inv(A)
    except RuntimeError:
        A_inv = torch.linalg.pinv(A)
    W_0 = B @ A_inv
    merging_vector = W_0
    if flag:
        Sigma_mean = Sigma_sum / T
        Delta_Res = torch.zeros_like(task_vectors[0], device=device)
        for W_t, S_t in zip(task_vectors, Sigmas):            # UNcentred task vectors here (Eq. 17)
            Delta_Res += W_t @ (S_t - Sigma_mean)

        Delta_Fused = Delta_Res + W_0
        U, S, Vh = torch.linalg.svd(Delta_Fused, full_matrices=False)

        r = S.numel()
        k = int(r * k_frac)
        S_fused_k = S[:k]
        sigma_iso = S_fused_k.mean()

        U_k = U[:, :k]
        V_k = Vh[:k, :].T
        merging_vector += sigma_iso * (U_k @ V_k.T)
    return merging_vector, float(gamma), bool(flag)


def ace_units(keys):
    """Float keys of the HF state dict -> list of units; a unit is a tuple of keys solved together: (q, k, v)_proj.weight
    of one layer (open_clip's fused in_proj_weight), every other key alone."""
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
def ace_tv(pre, fts, keys, eps, k_frac, tau=ACE_TAU, device=DEVICE):
    """Merged task vector of ACE-Merging (before scaling_coefficient), streamed unit by unit. Returns (tv on CPU,
    {unit name: {"gamma", "flag", "shape"}} for the closed-form units)."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False             # fp32 as the official code (PyTorch default)
    try:
        out, info = {}, {}
        for u in ace_units(keys):
            tvs = [torch.cat([ft[k] - pre[k] for k in u], 0) for ft in fts]
            if tvs[0].ndim != 2:                              # official is_1d_layer branch (incl. 4-D conv1, 1-D)
                assert len(u) == 1
                out[u[0]] = torch.mean(torch.stack([v.to(device) for v in tvs]), dim=0).cpu()
                continue
            m, g, f = ace_layer(tvs, eps, k_frac, tau, device)
            m = m.cpu()                                       # blocking copy
            info[u[0] if len(u) == 1 else u[0].replace("q_proj.weight", "in_proj(qkv).weight")] = \
                {"gamma": g, "flag": f, "shape": list(m.shape)}
            for k, part in zip(u, torch.split(m, [pre[k].shape[0] for k in u], 0)):
                out[k] = part.contiguous()
            del tvs, m
        return out, info
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _write_json_once(name, rec):
    if RECORD_DIR is None:
        return
    f = Path(RECORD_DIR) / name
    if f.exists():
        return
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.rename(f)


@auto_register_config
class ACEMerging(BaseAlgorithm):
    """theta = theta_0 + scaling_factor * ACE(tau_1..tau_T): per 2-D layer the closed form of Eq. (14) with centred
    column-Gram proxies, adaptive trace normalisation / spectral refinement when gamma > tau (official defaults
    tau = 0.3, k_frac = 0.3; paper Sec. 5.1 eps = 1e-5 for ViT, official signature eps = 1e-2), mean elsewhere."""

    def __init__(self, eps: float = 1e-5, k_frac: float = 0.3, tau: float = ACE_TAU, scaling_factor: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)

    @torch.no_grad()
    def run(self, modelpool):
        trim()
        pre, fts = load_states(modelpool)
        names = tuple(modelpool.model_names)
        tv, info = _cache_get(("ace", names, float(self.eps), float(self.k_frac), float(self.tau)),
                              lambda: ace_tv(pre, fts, float_keys(pre), float(self.eps), float(self.k_frac),
                                             float(self.tau)))
        n_flag = sum(v["flag"] for v in info.values())
        print(f"[ace] eps {self.eps} k_frac {self.k_frac} tau {self.tau}: {n_flag}/{len(info)} closed-form layers "
              f"with gamma > tau", flush=True)
        _write_json_once("ace_gamma.json", {"tau": float(self.tau), "tasks": list(names), "layers": info})
        return build_model(modelpool, apply_tv(pre, tv, self.scaling_factor))
