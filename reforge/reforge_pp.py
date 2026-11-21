#!/usr/bin/env python3
"""ReForge (DF / DA; inner sum | nb | anbr | bsum) on the merging benchmark, B/32 or L/14 (config.BACKBONE).

Port of the original ViT-B/32 scheme (2026-10-01): dataset100/fb/reforge_fb.py cmd_anchor /
cmd_refine, with the phase-1 inners of fb/phase1/reforge_gt.py (anbr) and reforge_gt_bsum.py (bsum). The numerics are
reforge_fb's, op for op:
  - For every encoder linear module (attn_in = q;k;v stacked, attn_out, mlp_fc, mlp_proj) the merged task-vector matrix
    solves  M (lam I + S1) = lam M0 + S2,  fp32, both TF32 flags off (precision stage "refine"):
        DF:  S1 = sum_t a_t V_t^T V_t,  S2 = sum_t a_t V_t (V_t^T V_t),  a_t = 1/||V_t||_F^2   (accumulated on the GPU
             in task order: S1 += w * g; S2 += w * (V @ g))
        DA:  S1 = sum_t G_t,  S2 = sum_t V_t G_t,  G_t = trace-normalised mean input second moment of task t's own
             fine-tuned model (forward pre-hooks on q_proj / out_proj / fc1 / fc2, all tokens, batch 64) on `shot` train
             images: the first `shot` of torch.randperm(n_train, seed 0) that the anchor chain's RegMean did not use
             (filled with RegMean images, and logged, only when a task has too few); positions recorded in result.json
    or, for a non-sum inner, inner_solvers.solve_nb / solve_anbr / solve_bsum on the stacked V_t (and G_t).
  - Segments = thirds of the encoder (config.segment_of_layer: 0-3/4-7/8-11 at 12 layers, 0-7/8-15/16-23 at 24); per
    segment one scale on every parameter of its layers and one lambda per module type (15 variables; + nb_eta with
    --nb-search-eta). Embeddings and pre/post layer norms = anchor, unscaled.
  - BO: XiGPSampler (optuna_xi_gp_sampler.py, byte-identical to the reference), seed --seed, 10 startup trials, xi = 0,
    scale in --scale-range (default [1, 1.3]; "1,1" fixes it), lambda log-uniform in --lambda-range ([1e-4, 1]), warm
    trial scale 1 / lambda 1e-3, --trials (200) COMPLETE trials, sequential (--n-jobs k > 1 is opt-in: k GPUs, one trial
    per GPU at a time, not reproducible). Resumes from O/optuna.db.
  - Objective: mean val accuracy (%) of common.ValCache (fp16 pixels, bf16 autocast, <= 1000 val images / task).
  - The selected model is tested once with common.FBEvaluator (FusionBench taskpool semantics) under stage "refine".
Experts are loaded one at a time from config.ckpt_dir(task). For the non-sum inners the stacked V_t / G_t live on the
GPU while --gpu-reserve leaves room (reforge_fb.Placement), the rest in pinned host memory (--nb-store pinned, the
reference), pageable host memory (host) or a numpy memmap under --nb-store-dir (memmap; same tensors, same numbers).

  reforge_pp.py anchor <n> regmean|iso_cts|lot|wudi [--params J] [--merged F] [--scale s] [--regmean-positions P] [--no-test]
        -> RUNS/<n>/reforge/anchor_<m>/{anchor.pt, meta.json[, report.json]}
        selection = RUNS/<n>/tuned_<m>/selected.json (else report.json["selected"]; no re-scan); artifact = its "merge" record
        (WORK/merged/<n>/<mdir>/<tag>.safetensors; B/32 records without it: iso_cts/frac<csf>, regmean/n<k>_r<ratio>);
        safetensors metadata kind "tau" -> anchor = theta_0 + tau * scale (FusionBench: state_dict_add(theta_0,
        state_dict_mul(tau, scaling_factor)); scale = the selection's lambda: ISO-CTS scaling_factor, RegMean 1 since its
        artifact is tau = theta_regmean - theta_0), kind "theta" -> anchor = the artifact. With the baseline stage's tv/
        store present the anchor is checked torch.equal against the model eval_job.py evaluated (meta equals_tuned_model).
        RegMean's train positions (default WORK/grams/n<k>/<task>.json, checked to be the default_rng(0) permutation
        prefix the Grams used) -> meta.json regmean_train_indices (passed down the chain for DA disjointness)
  reforge_pp.py score <n> --anchor-dir D --out F      ValCache val of an anchor, loaded as refine loads it
  reforge_pp.py refine <n> --anchor-dir D --setting free|assisted --inner sum|nb|anbr|bsum --out O
        [--nb-search-eta] [--nb-eta 0.05] [--beta-file F --gamma g] [--fixed-params P [--fixed-save]] ...
        -> O/{optuna.db, result.json, anchor.pt (scaled best = next round's anchor), meta.json, report.json}
        A refine output is itself a valid --anchor-dir (rounds r2, r3). --fixed-params: build + score val only for the
        given params (a json dict / list / result.json), write O/fixed.json; --fixed-save also writes entry 0's model as
        O/anchor.pt + meta.json.
RUNS = $MB_RUNS or WORK/runs. Task names are data names (config.data_name); B/32 records keyed by FusionBench names
(meta.json regmean_train_indices, measure / beta files) are accepted and mapped.
"""
import argparse
import json
import os
import queue
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if os.environ.get("MB_PYOVERLAY"):                       # reference: optuna (+ sqlalchemy, ...) from dataset100/fb/pyoverlay
    sys.path.append(os.environ["MB_PYOVERLAY"])

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

import common as P  # noqa: E402
import config as C  # noqa: E402
import inner_solvers as IS  # noqa: E402
from config import MODEL_ID, MODULE_TYPES, NUM_LAYERS, SEGMENTS, WORK, data_name  # noqa: E402

RUNS = C.RUNS                                            # $MB_RUNS or WORK/runs (config.py, shared with the baselines)
_LAYER = re.compile(r"^vision_model\.encoder\.layers\.(\d+)\.")


# ------------------------------------------------------------------------------------------------ model layout
def module_keys(layer):
    p = f"vision_model.encoder.layers.{layer}."
    return {"attn_in": [p + f"self_attn.{n}_proj.weight" for n in ("q", "k", "v")],
            "attn_out": [p + "self_attn.out_proj.weight"],
            "mlp_fc": [p + "mlp.fc1.weight"],
            "mlp_proj": [p + "mlp.fc2.weight"]}


def input_module(layer, mtype):
    """Module whose input is this module type's input (q, k and v share q_proj's)."""
    p = f"vision_model.encoder.layers.{layer}."
    return p + {"attn_in": "self_attn.q_proj", "attn_out": "self_attn.out_proj", "mlp_fc": "mlp.fc1", "mlp_proj": "mlp.fc2"}[mtype]


def segment_of(key, num_layers=None):
    """'first' / 'mid' / 'last' for a key of encoder layer i (config.segment_of_layer), None for any other key."""
    m = _LAYER.match(key)
    if not m:
        return None
    return C.segment_name(int(m.group(1)), num_layers)


def pretrained_sd():
    """theta_0 as reforge_fb.cmd_refine builds it: CLIPVisionModel state dict (vision_model.* keys), floats .float()."""
    from transformers import CLIPVisionModel
    ptm = CLIPVisionModel.from_pretrained(MODEL_ID)
    return {k: v.float() if v.is_floating_point() else v for k, v in ptm.state_dict().items()}


def load_expert(task):
    """One fine-tuned expert's state dict (= FusionBench CLIPVisionModelPool.load_model(task).state_dict())."""
    from transformers import CLIPVisionModel
    m = CLIPVisionModel.from_pretrained(C.ckpt_dir(task))
    sd = m.state_dict()
    del m
    return sd


def norm_used(used):
    """regmean_train_indices with data-name keys (B/32 records use FusionBench names)."""
    return {data_name(t): sorted(set(int(i) for i in v)) for t, v in (used or {}).items()}


def check_backbone(meta, what):
    b = meta.get("backbone")
    assert b in (None, C.BACKBONE), f"{what} was made for BACKBONE={b}, this run is {C.BACKBONE}"


# ------------------------------------------------------------------------------------------------ DA images
def da_positions(n, banned, shot):
    """reforge_fb.da_indices on n train rows: `shot` positions of the seed-0 torch.randperm, those not in `banned`
    (the chain's RegMean images) first; returns (positions in permutation order, #positions taken from `banned`)."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    ban = set(banned)
    idx = [i for i in perm if i not in ban][:shot]
    k = len(idx)
    idx += [i for i in perm if i in ban][:shot - k]
    return idx, len(idx) - k


# ------------------------------------------------------------------------------------------------ storage
class Placement:
    """reforge_fb.Placement: tensors on the GPU while a byte budget lasts, the rest on the host (moved per use).
    host = 'pinned' (reference: x.pin_memory()), 'host' (pageable, no copy) or 'memmap' (the memmap-backed tensor)."""

    def __init__(self, device, budget, host="pinned"):
        self.device, self.left, self.host = device, budget, host

    def put(self, x):
        b = x.numel() * x.element_size()
        if b <= self.left:
            self.left -= b
            return x.to(self.device)
        return x.pin_memory() if self.host == "pinned" else x

    def get(self, x):
        return x if x.device.type == "cuda" else x.to(self.device, non_blocking=True)


class _Buffers:
    """Host buffers (T, rows, cols) fp32 for the stacked V_t / G_t of the non-sum inners, filled one task at a time
    (reforge_fb appends per task and torch.stack's at the end: same values, without the transient second copy)."""

    def __init__(self, mode, root):
        self.mode, self.root, self.mm = mode, Path(root) if root else None, []
        if mode == "memmap":
            assert self.root is not None, "--nb-store memmap needs --nb-store-dir (local disk)"
            self.root.mkdir(parents=True, exist_ok=True)

    def new(self, shape, name):
        if self.mode != "memmap":
            return torch.empty(shape, dtype=torch.float32)
        mm = np.lib.format.open_memmap(self.root / f"{name}.npy", mode="w+", dtype=np.float32, shape=tuple(shape))
        self.mm.append(mm)
        return torch.from_numpy(mm)

    def flush(self):
        for mm in self.mm:
            mm.flush()


# ------------------------------------------------------------------------------------------------ collect
def _da_pixels(task, banned, shot, processor, workers):
    """local: the DA images of one task as one fp32 tensor [len(idx), 3, 224, 224] = the original DataLoader's
    batches stacked, plus the positions. Cached under WORK/da_pixel_cache/ when that directory exists: common.Split
    loads the whole train split (about 25 GB for tissuemnist) to take `shot` images, and the DA images of a set and
    RegMean exclusion are the same for every DA run. The cached tensor is byte-identical to a fresh build."""
    import hashlib
    root = WORK / "da_pixel_cache"
    key = hashlib.md5(json.dumps({"task": data_name(task), "banned": sorted(int(b) for b in banned), "shot": int(shot),
                                  "model": MODEL_ID}, sort_keys=True).encode()).hexdigest()[:16]
    f = root / f"{data_name(task)}_{key}.pt"
    if root.is_dir() and f.exists():
        return torch.load(f, map_location="cpu", weights_only=False)
    sp = P.Split(task, "train")
    assert not banned or max(banned) < sp.n_split, f"{task}: RegMean positions outside the train split"
    idx, overlap = da_positions(sp.n_split, banned, shot)
    ds = Subset(P.Processed(sp, processor), idx)
    pixels = torch.cat([x for x, _ in DataLoader(ds, batch_size=64, num_workers=workers)])
    out = {"idx": idx, "overlap": overlap, "n_split": int(sp.n_split), "pixels": pixels}
    del ds, sp
    if root.is_dir():
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        torch.save(out, tmp)
        os.replace(tmp, f)
    return out


@torch.no_grad()
def collect(tasks, ptm_sd, setting, inner, device, used, place, shot=128, workers=8, nb_store="pinned",
            nb_store_dir=None, loader=load_expert, keep_layers=()):
    """reforge_fb.collect: one pass over the experts (loaded one at a time). Returns pre[(layer, mtype)] with S1, S2
    (inner sum) or V (+ Gs for DA) (other inners), and the DA log {task: {n, overlap_with_regmean, first, positions,
    n_train}}. keep_layers: layers whose V_t (and G_t) are also kept on the host (precompute check, sum inner)."""
    stack = inner != "sum"
    processor = None
    if setting == "assisted":
        from transformers import CLIPVisionModel
        processor = P.processor()
        shell = CLIPVisionModel.from_pretrained(MODEL_ID).to(device).eval()
        mods = dict(shell.named_modules())
    pre = {(l, t): {"keys": ks, "splits": [ptm_sd[k].shape[0] for k in ks]} for l in range(NUM_LAYERS)
           for t, ks in module_keys(l).items()}
    bufs = _Buffers(nb_store, nb_store_dir) if stack else None
    T = len(tasks)
    for (l, t), p in pre.items():
        d_out, d_in = sum(p["splits"]), ptm_sd[p["keys"][0]].shape[1]
        if not stack:
            p["S1"] = torch.zeros(d_in, d_in, device=device)
            p["S2"] = torch.zeros(d_out, d_in, device=device)
        else:
            p["V"] = bufs.new((T, d_out, d_in), f"L{l}_{t}_V")
            p["Gs"] = bufs.new((T, d_in, d_in), f"L{l}_{t}_G") if processor is not None else None
        if l in keep_layers:
            p["chk_V"], p["chk_G"] = [], []
    da_log = {}
    for j, task in enumerate(tasks):
        ft = loader(task)
        G = None
        if processor is not None:
            shell.load_state_dict(ft)
            banned = used.get(data_name(task), [])           # positions into splits/<task>/train.npy, as da_positions'
            px = _da_pixels(task, banned, shot, processor, workers)   # local: cached DA images (same bytes)
            idx, overlap = px["idx"], px["overlap"]
            da_log[task] = {"n": len(idx), "overlap_with_regmean": overlap, "first": idx[:8], "positions": idx,
                            "n_train": int(px["n_split"])}
            if overlap:
                print(f"[DA] {task}: only {len(idx) - overlap} train images unused by RegMean, {overlap} shared", flush=True)
            sums = {k: 0 for k in pre}
            cnt = {k: 0 for k in pre}

            def hook(k):
                def f(_m, inp):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    sums[k] = sums[k] + x.T @ x
                    cnt[k] += x.shape[0]
                return f
            hs = [mods[input_module(l, t)].register_forward_pre_hook(hook((l, t))) for (l, t) in pre]
            for i in range(0, len(idx), 64):                 # = the DataLoader(batch_size=64) batches
                shell(pixel_values=px["pixels"][i:i + 64].to(device))
            for h in hs:
                h.remove()
            del px
            G = {}
            for k in pre:
                s = sums[k] / max(cnt[k], 1)
                G[k] = s / torch.trace(s).clamp_min(1e-12)
            del sums
        for k, p in pre.items():
            Vt = torch.cat([ft[x].float() - ptm_sd[x].float() for x in p["keys"]], 0)
            if not stack:
                Vt = Vt.to(device)
                if G is None:
                    g = Vt.T @ Vt
                    w = 1.0 / torch.sum(Vt * Vt).clamp_min(1e-12)
                    p["S1"] += w * g
                    p["S2"] += w * (Vt @ g)
                else:
                    p["S1"] += G[k]
                    p["S2"] += Vt @ G[k]
            else:
                p["V"][j].copy_(Vt)
                if G is not None:
                    p["Gs"][j].copy_(G[k].cpu())
            if "chk_V" in p:
                p["chk_V"].append(Vt.cpu())
                if G is not None:
                    p["chk_G"].append(G[k].cpu())
        del ft, G
        print(f"[collect] {j + 1}/{len(tasks)} {task}", flush=True)
    if stack:                                            # GPU while the budget lasts, in reforge_fb's order
        bufs.flush()
        for p in pre.values():
            p["V"] = place.put(p["V"])
            p["Gs"] = place.put(p["Gs"]) if p["Gs"] is not None else None
    if processor is not None:
        del shell, mods
        torch.cuda.empty_cache()
    return pre, da_log


# ------------------------------------------------------------------------------------------------ build
@torch.no_grad()
def refined_vector(anchor, pre, scales, lambdas, place, nb=None, stats=None, solver=IS.solve_nb, ref=None):
    """reforge_fb.refined_vector; `solver` is what it calls for a non-sum inner (reforge_gt patches solve_nb the same
    way). local (Table 3): ref = the reference's deployed task vector (--ref-dir); a solver with wants_ref (nsumr)
    evaluates d_t at ref's unit, and a unit it leaves to the residual fallback (None) keeps ref's deployed value,
    without the segment scale (B/32 fixed round, App. B numerics). ref = None: the original code path."""
    vec = {k: v.clone() for k, v in anchor.items()}
    noscale = set()
    for (l, t), p in pre.items():
        lam = lambdas[segment_of(f"vision_model.encoder.layers.{l}.")][t]
        M0 = torch.cat([anchor[k] for k in p["keys"]], 0)
        if nb is None:
            A = lam * torch.eye(p["S1"].shape[0], device=M0.device) + p["S1"]
            M = torch.linalg.solve(A.T, (lam * M0 + p["S2"]).T).T
        else:
            V = place.get(p["V"])
            if p["Gs"] is None:                           # data-free G_t, rebuilt as anchor_utils does per call
                Gs = [V[j].T @ V[j] / torch.sum(V[j] * V[j]).clamp_min(1e-12) for j in range(V.shape[0])]
            else:
                Gs = place.get(p["Gs"])
            if getattr(solver, "wants_ref", False):       # local (Table 3): nsumr
                assert ref is not None, "inner nsumr needs --ref-dir"
                Mr = torch.cat([ref[k] for k in p["keys"]], 0)
                M = solver(V, Gs, M0, lam, eta=nb[0], iters=nb[1], stats=stats, Mref=Mr)
                if M is None:                             # residual fallback: R's deployed unit, no second scaling
                    M = Mr
                    noscale.update(p["keys"])
            else:
                M = solver(V, Gs, M0, lam, eta=nb[0], iters=nb[1], stats=stats)
            del V, Gs
        for k, part in zip(p["keys"], torch.split(M, p["splits"], 0)):
            vec[k] = part
    for k in vec:
        s = segment_of(k)
        if s is not None and k not in noscale:
            vec[k] = vec[k] * scales[s]
    if stats is not None and noscale:
        stats["ref_fallback_keys"] = len(noscale)
    return vec


def build_vector(inner, anchor, pre, place, scales, lambdas, eta, iters, beta=None, stats=None, ref=None):
    """reforge_gt.build_vector for the ported inners (local: ref only reaches the nsumr inner)."""
    if inner == "sum":
        return refined_vector(anchor, pre, scales, lambdas, place, nb=None, stats=stats)
    if inner == "nb":
        return refined_vector(anchor, pre, scales, lambdas, place, nb=(eta, iters), stats=stats)
    return refined_vector(anchor, pre, scales, lambdas, place, nb=(eta if eta is not None else 0.0, iters), stats=stats,
                          solver=IS.inner_solver(inner, beta=beta), ref=ref if inner in IS.REF_INNERS else None)


def params_of(e):
    scales = {s: float(e[f"scale_{s}"]) for s in SEGMENTS}
    lambdas = {s: {t: float(e[f"lambda_{s}_{t}"]) for t in MODULE_TYPES} for s in SEGMENTS}
    return scales, lambdas


class Ctx:
    """What one trial needs on one GPU: model, theta_0, anchor vector, per-module state, val cache, heads."""

    def __init__(self, device, model, ptm_dev, anchor, pre, place, cache, heads, proj):
        self.device, self.model, self.ptm_dev, self.anchor, self.pre = device, model, ptm_dev, anchor, pre
        self.place, self.cache, self.heads, self.proj = place, cache, heads, proj

    def load(self, vec):                                  # reforge_fb.cmd_refine's load
        self.model.load_state_dict({k: self.ptm_dev[k] + vec[k] if k in vec else self.ptm_dev[k] for k in self.ptm_dev})
        return self.model

    def score(self, vec):
        return self.cache.score(self.load(vec).vision_model, self.proj, self.heads)

    def replicate(self, device, tasks, ptm_sd):
        """A context on another GPU (--n-jobs > 1): GPU-resident state copied, host-resident state shared."""
        from transformers import CLIPVisionModel
        pre = {}
        for key, p in self.pre.items():
            q = {}
            for name, x in p.items():
                q[name] = x.to(device) if isinstance(x, torch.Tensor) and x.device.type == "cuda" else x
            pre[key] = q
        return Ctx(device, CLIPVisionModel.from_pretrained(MODEL_ID).to(device).eval(),
                   {k: v.to(device) for k, v in ptm_sd.items()}, {k: v.to(device) for k, v in self.anchor.items()}, pre,
                   Placement(device, 0, self.place.host), P.ValCache(tasks, device), P.heads(device, tasks),
                   P.clip_parts(device)[0].visual_projection)


def anchor_delta(anchor_dir, ptm_sd, device):
    """(anchor_sd, {key: anchor - theta_0 on device}) exactly as reforge_fb.cmd_refine."""
    anchor_sd = torch.load(Path(anchor_dir) / "anchor.pt", map_location="cpu")
    fkeys = [k for k, v in ptm_sd.items() if v.is_floating_point()]
    return anchor_sd, {k: (anchor_sd[k].float() - ptm_sd[k]).to(device) for k in fkeys}


def test_eval(tasks, sd, device, stage):
    """FusionBench-taskpool test (common.FBEvaluator) of a vision state dict; report keys = FusionBench names."""
    from transformers import CLIPVisionModel
    model = CLIPVisionModel.from_pretrained(MODEL_ID)
    model.load_state_dict(sd)
    model = model.to(device).eval()
    with P.precision(stage):
        return P.FBEvaluator(device, hd=P.heads(device, tasks)).evaluate(model, tasks, split="test", fb_keys=True)


@torch.no_grad()
def precompute_check(pre, anchor, setting, device):
    """The repo's precompute check (reforge_clip100): layer-0 closed forms vs the verbatim ReForge functions
    (reforge_core.ref_df / ref_da) in float64, lam in {1e-3, 0.1}; relative errors, logged only."""
    import reforge_core as rc
    out = []
    for (l, t), p in pre.items():
        if "chk_V" not in p:
            continue
        V = torch.stack(p["chk_V"])
        M0 = torch.cat([anchor[k] for k in p["keys"]], 0)
        for lam in (1e-3, 0.1):
            A = lam * torch.eye(p["S1"].shape[0], device=M0.device) + p["S1"]
            mine = torch.linalg.solve(A.T, (lam * M0 + p["S2"]).T).T.cpu()
            if setting == "free":
                ref = rc.ref_df(V.double(), M0.double(), lam, device=device).float()
            else:
                ref = rc.ref_da(V.double(), [g.double() for g in p["chk_G"]], M0.double(), lam, 0.0, device=device).float()
            out.append([f"{l}.{t}", lam, float((mine - ref).norm() / ref.norm().clamp_min(1e-30))])
        del p["chk_V"], p["chk_G"]
    return out


# ------------------------------------------------------------------------------------------------ anchor
def merged_path(n, method, params):
    """Default location of the baseline stage's merged task vector for the selected params (COMPARISON.md 4.3).
    lot / wudi (references of the reweighting-transfer batches 5-6): baselines_jobs.merge_spec's lot/lot, wudi/it<N>."""
    if method == "iso_cts":
        return WORK / "merged" / n / "iso_cts" / f"frac{float(params['common_space_fraction']):g}.safetensors"
    if method == "lot":
        return WORK / "merged" / n / "lot" / "lot.safetensors"
    if method == "wudi":
        return WORK / "merged" / n / "wudi" / f"it{int(params['iter_num'])}.safetensors"
    return (WORK / "merged" / n / "regmean" /
            f"n{int(params['num_regmean_examples'])}_r{float(params['reduce_non_diagonal_ratio']):g}.safetensors")


def default_scale(method, params):
    return float(params["scaling_factor"]) if method in ("iso_cts", "lot") else 1.0


def load_regmean_positions(src, tasks):
    """{data name: sorted train positions} from a json file ({task: [..] or {"positions": [..]}}) or a directory of
    <task>.json files ({"positions": [..]} or a list)."""
    src = Path(src)

    def pos(v):
        return v["positions"] if isinstance(v, dict) else v
    if src.is_file():
        d = {data_name(t): pos(v) for t, v in json.loads(src.read_text()).items()}
    else:
        d = {}
        for t in tasks:
            f = src / f"{data_name(t)}.json"
            if f.exists():
                d[data_name(t)] = pos(json.loads(f.read_text()))
    missing = [t for t in tasks if data_name(t) not in d]
    assert not missing, f"{src}: no RegMean train positions for {missing}"
    return norm_used({t: d[data_name(t)] for t in tasks})


def verify_gram_positions(src, tasks, k, merged_meta=None):
    """The RegMean train positions recorded by grams_job.py (grams/n<k>/<task>.json) are exactly the first
    n_used = min(n_train, ceil(k / 32) * 32) entries of np.random.default_rng(0).permutation(n_train) (grams_job.GRAM_RULE),
    i.e. the images whose Grams the merge used; with the merged artifact's meta also n_used == its images_used[task].
    Raises AssertionError otherwise. Returns {task: n_used}."""
    out = {}
    used_by_merge = (merged_meta or {}).get("images_used") or {}
    for t in tasks:
        j = json.loads((Path(src) / f"{data_name(t)}.json").read_text())
        n_train, n_used = int(j["n_train"]), int(j["n_used"])
        assert j["rule"] == "np.random.default_rng(0).permutation(n_train)[:k]", (t, j["rule"])
        assert int(j["num_regmean_examples"]) == int(k), (t, j["num_regmean_examples"], k)
        assert n_used == min(n_train, -(-int(k) // 32) * 32), (t, n_used, n_train, k)
        want = np.random.default_rng(0).permutation(n_train)[:n_used].tolist()
        assert [int(i) for i in j["positions"]] == want, f"{t}: recorded RegMean positions != seed-0 permutation prefix"
        if data_name(t) in used_by_merge:
            assert int(used_by_merge[data_name(t)]) == n_used, (t, used_by_merge[data_name(t)], n_used)
        out[data_name(t)] = n_used
    return out


def cmd_anchor(a):
    """Val-selected baseline merge (RUNS/<n>/tuned_<m>/selected.json, else report.json["selected"]) as the ReForge
    anchor, bitwise equal to the model the baseline stage evaluated for that selection.
    Artifact: --merged, else the selection's own record report["selected"]["merge"] = {mdir, tag, lambda, kind} (written
    by eval_job.py / aggregate.py), else (B/32 records without it) merged_path(n, method, params).
    The safetensors metadata "kind" decides the model: "theta" -> the artifact is the merged weights (scale ignored);
    "tau" (or no metadata) -> theta_0 + tau * scale, scale = --scale, else the selection's lambda (ISO-CTS: its
    scaling_factor; RegMean: 1.0, its artifact is tau = theta_regmean - theta_0), else default_scale.
    When the baseline stage's task-vector store exists, theta_0 (CLIPVisionModel.from_pretrained, what refine uses) is
    checked torch.equal against WORK/tv/pretrained.pt and the anchor against merge_job.model_state(...) = the evaluated
    model (meta.json equals_tuned_model); a mismatch is an error."""
    import merge_job as MJ
    tasks = C.task_sets()[a.n]
    out = Path(a.out) if a.out else RUNS / a.n / a.root / f"anchor_{a.method}"
    out.mkdir(parents=True, exist_ok=True)
    tdir = RUNS / a.n / f"tuned_{a.method}"
    if a.params:
        sel = {"params": json.loads(a.params), "val_avg": None}
    elif (tdir / "selected.json").exists():                  # the finalize selection (aggregate.py select)
        sel = json.loads((tdir / "selected.json").read_text())
        if (tdir / "report.json").exists():                  # its test report, when already written, must agree
            rsel = json.loads((tdir / "report.json").read_text())["selected"]
            assert json.dumps(rsel["params"], sort_keys=True) == json.dumps(sel["params"], sort_keys=True), (rsel, sel)
    else:                                                    # B/32 records: the selection inside report.json
        sel = json.loads((tdir / "report.json").read_text())["selected"]
    params = sel["params"]
    rec = sel.get("merge") if not a.params else None       # the baseline stage's {mdir, tag, lambda[, kind]}
    if a.merged:
        merged = Path(a.merged)
    elif rec and rec.get("mdir"):
        merged = MJ.merged_path(a.n, rec["mdir"], rec["tag"])
        assert merged == merged_path(a.n, a.method, params), (merged, merged_path(a.n, a.method, params))
    else:
        merged = merged_path(a.n, a.method, params)
    assert merged.exists(), f"merged task vector {merged} not found (baseline stage), or pass --merged"
    t0 = time.time()
    tensors, kind, mmeta = MJ.load_merged_file(merged)
    if rec and rec.get("kind"):
        assert rec["kind"] == kind, f"{merged}: kind {kind}, but the selection was evaluated as {rec['kind']}"
    lam_rec = rec.get("lambda") if rec else None
    if lam_rec is not None:
        assert float(lam_rec) == default_scale(a.method, params), (lam_rec, params)
    scale = a.scale if a.scale is not None else (float(lam_rec) if lam_rec is not None else default_scale(a.method, params))
    theta0 = pretrained_sd()
    theta0_src = f"CLIPVisionModel.from_pretrained({MODEL_ID})"
    store_f = WORK / "tv" / "pretrained.pt"
    theta0_store = None
    if store_f.exists():
        theta0_store = torch.load(store_f)
        st = C.to_hf_keys(theta0_store)
        assert set(st) == set(theta0) and all(torch.equal(st[k], theta0[k]) for k in st), \
            f"theta_0 of refine (pretrained_sd) differs from the baseline stage's {store_f}"
        theta0_src += f" == {store_f} (torch.equal)"
        del st
    store_keys = not all(k.startswith(C.HF_PREFIX) for k in tensors)
    tau = C.to_hf_keys(tensors) if store_keys else tensors
    extra = sorted(set(tau) - set(theta0))
    assert not extra, f"{merged}: keys not in the vision model: {extra[:5]}"
    missing = sorted(set(theta0) - set(tau))
    if missing:
        assert kind == "tau", f"{merged}: a theta artifact must hold every key, missing {missing[:5]}"
        print(f"[anchor] {len(missing)} keys not in tau, kept at theta_0: {missing[:5]}", flush=True)
    if kind == "theta":
        if a.scale is not None:
            print(f"[anchor] --scale {a.scale} ignored: {merged} holds merged weights (kind theta)", flush=True)
        scale = None
        sd = {k: tau[k].to(theta0[k].dtype) for k in theta0}
    else:
        # FusionBench: state_dict_add(pretrained, state_dict_mul(merged_tv, scaling_factor))
        sd = {k: (theta0[k] + tau[k].to(theta0[k].dtype) * scale) if k in tau else theta0[k] for k in theta0}
    equals_tuned = None
    if rec and rec.get("mdir") and not a.merged and a.scale is None and theta0_store is not None and store_keys:
        ev = C.to_hf_keys(MJ.model_state(theta0_store, tensors, kind, rec["lambda"]))   # = eval_job.py's model
        equals_tuned = set(ev) == set(sd) and all(torch.equal(ev[k], sd[k]) for k in ev)
        assert equals_tuned, f"anchor != the model the baseline stage evaluated for {rec}"
        del ev
    used, pos_check = {}, None
    if a.method == "regmean":
        k = int(params["num_regmean_examples"])
        src = Path(a.regmean_positions) if a.regmean_positions else WORK / "grams" / f"n{k}"
        used = load_regmean_positions(src, tasks)
        if not a.regmean_positions:
            pos_check = verify_gram_positions(src, tasks, k, mmeta)
            assert all(len(used[t]) == pos_check[t] for t in used), "duplicate RegMean positions"
    torch.save(sd, out / "anchor.pt")
    meta = {"kind": "fusionbench", "set": a.n, "method": a.method, "params": params, "val_avg_sweep": sel.get("val_avg"),
            "merged": str(merged.resolve()), "merged_kind": kind, "scale": scale, "selection_merge": rec,
            "theta0_source": theta0_src, "equals_tuned_model": equals_tuned, "merge_seconds": round(time.time() - t0),
            "regmean_train_indices": used, "regmean_images_per_task": {t: len(v) for t, v in used.items()},
            "regmean_positions_verified": pos_check is not None,
            "backbone": C.BACKBONE, "variant": C.VARIANT, "config": C.describe()}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"[anchor] {a.method} {params} kind {kind} scale {scale} from {merged}; equals tuned model: {equals_tuned}; "
          "RegMean images per task:", sorted(set(meta["regmean_images_per_task"].values())) or "none", flush=True)
    if a.no_test:
        return
    rep = test_eval(tasks, sd, C.DEVICE0, "fb")            # reforge_fb.cmd_anchor tests at the torch defaults
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print("[anchor] test average", rep["average"]["accuracy"], flush=True)


def cmd_score(a):
    """ValCache val of an anchor dir (anchor.pt), loaded as cmd_refine loads its anchor."""
    from transformers import CLIPVisionModel
    P.set_precision("refine")
    tasks = C.task_sets()[a.n]
    device = torch.device(C.DEVICE0)
    ptm_sd = pretrained_sd()
    _, anchor = anchor_delta(a.anchor_dir, ptm_sd, device)
    heads = P.heads(device, tasks)
    proj = P.clip_parts(device)[0].visual_projection
    cache = P.ValCache(tasks, device)
    ctx = Ctx(device, CLIPVisionModel.from_pretrained(MODEL_ID).to(device).eval(), {k: v.to(device) for k, v in ptm_sd.items()},
              anchor, None, None, cache, heads, proj)
    mean, accs = ctx.score(anchor)
    rec = {"anchor_dir": str(Path(a.anchor_dir).resolve()), "set": a.n, "gpu": P.device_name(0),
           "anchor_val_mean": mean, "anchor_val_accs": accs, "precision": P.precision_state(), "config": C.describe()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"[score] {a.anchor_dir}: val mean={mean!r}", flush=True)


# ------------------------------------------------------------------------------------------------ refine
def save_model(out, ptm_sd, ptm_dev, vec, anchor_sd, meta):
    sd = {k: (ptm_dev[k] + vec[k]).cpu() if k in vec else ptm_sd[k] for k in ptm_sd}
    sd = {k: v.to(anchor_sd[k].dtype) for k, v in sd.items()}
    torch.save(sd, out / "anchor.pt")                     # the next round's anchor
    (out / "meta.json").write_text(json.dumps(meta))
    return sd


def cmd_refine(a):
    from transformers import CLIPVisionModel
    P.set_precision("refine")                             # fp32 as the reference implementation
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.anchor_dir).resolve()
    ameta = json.loads((src / "meta.json").read_text())
    check_backbone(ameta, src)
    used = norm_used(ameta.get("regmean_train_indices", {}))
    tasks = C.task_sets()[a.n]
    assert a.beta_file or a.inner not in IS.BETA_INNERS, f"--inner {a.inner} needs --beta-file"
    chain = ameta.get("chain", []) + [str(src)]
    # local (Table 3 fixed round): reference R != regularisation anchor A. R's deployed model gives d_t (inner nsumr)
    # and the residual fallback; measure files taken on R pass check_measure_source through chain_chk (meta chain
    # unchanged).
    ref_dir = Path(a.ref_dir).resolve() if a.ref_dir else None
    assert ref_dir is None or a.fixed_params is not None, "--ref-dir is for --fixed-params runs only"
    assert a.inner not in IS.REF_INNERS or ref_dir is not None, f"--inner {a.inner} needs --ref-dir"
    if ref_dir is not None:
        check_backbone(json.loads((ref_dir / "meta.json").read_text()), ref_dir)
    chain_chk = chain + ([str(ref_dir)] if ref_dir is not None else [])
    sources = {"beta": IS.check_measure_source(a.beta_file, a.n, chain_chk)} if a.beta_file else {}
    beta_raw = IS.load_task_values(a.beta_file, "beta", tasks) if a.beta_file else None
    beta = IS.anbr_beta(beta_raw, a.gamma) if beta_raw is not None else None
    device = torch.device(C.DEVICE0)
    ptm_sd = pretrained_sd()
    anchor_sd, anchor = anchor_delta(src, ptm_sd, device)
    ref = anchor_delta(ref_dir, ptm_sd, device)[1] if ref_dir is not None else None   # theta_R - theta_0, deployed
    res = {"args": vars(a), "config": C.describe(),
           "anchor": {"dir": str(src), "kind": ameta["kind"], "chain": chain},
           "gt": {"inner": a.inner, "tasks": tasks, "beta": dict(zip(tasks, beta)) if beta else None,
                  "gamma": a.gamma if beta else None, "measure_sources": sources}}
    if ref_dir is not None:
        res["reference"] = {"dir": str(ref_dir), "role": "d_t (inner nsumr) and its residual fallback"}
    fixed = a.fixed_params is not None
    rname = "fixed.json" if fixed else "result.json"
    dump = lambda: (out / rname).write_text(json.dumps(res, indent=1))  # noqa: E731

    gpu_total = P.device_total_memory(device)
    heads = P.heads(device, tasks)
    proj = P.clip_parts(device)[0].visual_projection
    cache = P.ValCache(tasks, device)
    used_now = torch.cuda.memory_allocated() if C.DEVICE == "cuda" else 0
    place = Placement(device, budget=max(gpu_total - used_now - a.gpu_reserve * 2**30, 0),
                      host=a.nb_store)
    t0 = time.time()
    pre, da_log = collect(tasks, ptm_sd, a.setting, a.inner, device, used, place, a.shot, a.workers, a.nb_store,
                          a.nb_store_dir, keep_layers=(0,) if (a.precompute_check and a.inner == "sum") else ())
    res["collect_seconds"] = round(time.time() - t0)
    res["da_first_indices"] = da_log
    res["gpu"] = P.device_name(0)
    model = CLIPVisionModel.from_pretrained(MODEL_ID).to(device).eval()
    ptm_dev = {k: v.to(device) for k, v in ptm_sd.items()}
    ctx0 = Ctx(device, model, ptm_dev, anchor, pre, place, cache, heads, proj)

    res["anchor_val_mean"], res["anchor_val_accs"] = ctx0.score(anchor)
    print(f"[anchor] val mean={res['anchor_val_mean']:.2f}", flush=True)
    if a.precompute_check and a.inner == "sum":
        res["precompute_check"] = precompute_check(pre, anchor, a.setting, device)
        print(f"[precompute check] max rel. err {max(c[2] for c in res['precompute_check']):.3g}", flush=True)
    dump()

    def meta_of(kind, best_params):
        return {"kind": kind, "set": a.n, "regmean_train_indices": used, "chain": chain, "best_params": best_params,
                "gt": res["gt"], "backbone": C.BACKBONE, "variant": C.VARIANT,
                "reference": str(ref_dir) if ref_dir is not None else None}

    if fixed:
        res["fixed"] = []
        for i, e in enumerate(IS.load_params(a.fixed_params)):
            inner = e.get("_inner", a.inner)
            assert inner in IS.INNERS and (inner == "sum") == (a.inner == "sum"), \
                f"entry {i}: inner {inner} needs a different collect than --inner {a.inner}"
            assert inner not in IS.REF_INNERS or ref is not None, f"entry {i}: inner {inner} needs --ref-dir"
            scales, lambdas = params_of(e)
            eta = float(e.get("nb_eta", a.nb_eta))
            gamma = float(e.get("_gamma", a.gamma))
            braw = beta_raw
            if e.get("_beta_file"):                       # local (plan v3): per-entry beta file (controls, subsets)
                IS.check_measure_source(e["_beta_file"], a.n, chain_chk)
                braw = IS.load_task_values(e["_beta_file"], "beta", tasks)
            assert inner not in IS.BETA_INNERS or braw is not None, "--beta-file needed"
            b = IS.anbr_beta(braw, gamma) if inner in IS.BETA_INNERS else None
            stats = {"_d_log": []} if os.environ.get("MB_DUMP_D") == "1" else {}   # local diagnostic
            t1 = time.time()
            vec = build_vector(inner, anchor, pre, place, scales, lambdas, eta, a.nb_iters, beta=b, stats=stats, ref=ref)
            mean, accs = ctx0.score(vec)
            rec = {"entry": i, "label": e.get("_label"), "inner": inner, "params": e, "eta": eta,
                   "gamma": gamma if inner in IS.BETA_INNERS else None, "val_mean": mean, "val_accs": accs,
                   "inner_stats": stats, "seconds": round(time.time() - t1, 1)}
            if i == 0 and a.fixed_save:
                save_model(out, ptm_sd, ptm_dev, vec, anchor_sd, meta_of(f"reforge_{a.setting}_{inner}_fixed", e))
                rec["saved"] = str(out / "anchor.pt")
            if a.fixed_save_all:                          # local (plan v3): every entry's model -> O/e<i>_<label>/
                ed = out / f"e{i}_{e.get('_label') or inner}"
                ed.mkdir(parents=True, exist_ok=True)
                save_model(ed, ptm_sd, ptm_dev, vec, anchor_sd, meta_of(f"reforge_{a.setting}_{inner}_fixed", e))
                rec["saved_dir"] = str(ed)
            rec["beta_file"] = e.get("_beta_file")
            rec["beta"] = dict(zip(tasks, b)) if b is not None else None
            del vec
            res["fixed"].append(rec)
            dump()
            print(f"[fixed {i}] inner={inner} label={e.get('_label')} eta={eta:g}"
                  + (f" gamma={gamma:g}" if inner in IS.BETA_INNERS else "")
                  + f" val mean={mean!r} ({rec['seconds']}s) stats={ {k: v for k, v in stats.items() if k != '_d_log'} }", flush=True)
            for t in tasks:
                print(f"    {t:32s} {accs[t]:8.4f}  (anchor {res['anchor_val_accs'][t]:8.4f})", flush=True)
        return

    import optuna
    from optuna_xi_gp_sampler import XiGPSampler
    ctxs = [ctx0]
    if a.n_jobs > 1:
        assert torch.cuda.device_count() >= a.n_jobs, f"--n-jobs {a.n_jobs} needs as many GPUs"
        ctxs += [ctx0.replicate(torch.device(f"cuda:{i}"), tasks, ptm_sd) for i in range(1, a.n_jobs)]
    pool = queue.Queue()
    for c in ctxs:
        pool.put(c)
    tag = f"reforge_{a.setting}_{a.inner}_{a.n}"
    study = optuna.create_study(direction="maximize", sampler=XiGPSampler(seed=a.seed, n_startup_trials=10, ei_xi=0.0),
                                storage=f"sqlite:///{out}/optuna.db", study_name=tag, load_if_exists=True)
    lo_s, hi_s = a.scale_range
    lo_l, hi_l = a.lambda_range
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not study.trials:
        warm = {}
        for s in SEGMENTS:
            warm[f"scale_{s}"] = min(max(1.0, lo_s), hi_s)
            for t in MODULE_TYPES:
                warm[f"lambda_{s}_{t}"] = min(max(1e-3, lo_l), hi_l)
        if a.search_gamma:                                 # local: warm trial at --gamma
            warm["gamma"] = min(max(float(a.gamma), a.search_gamma[0]), a.search_gamma[1])
        study.enqueue_trial(warm)
    print(f"[study] {len(done)} completed trials found, running {max(a.trials - len(done), 0)} more", flush=True)
    search_eta = a.inner in IS.ETA_INNERS and a.nb_search_eta

    def params(trial):
        scales = {s: trial.suggest_float(f"scale_{s}", lo_s, hi_s) for s in SEGMENTS}
        lambdas = {s: {t: trial.suggest_float(f"lambda_{s}_{t}", lo_l, hi_l, log=True) for t in MODULE_TYPES} for s in SEGMENTS}
        # reforge+NB branch (REFORGE_NB_SEARCH_ETA=1): one global eta, log-uniform in [1e-3, 10], a 16th variable
        eta = trial.suggest_float("nb_eta", 1e-3, 10.0, log=True) if search_eta else (a.nb_eta if a.inner in IS.ETA_INNERS else None)
        return scales, lambdas, eta

    def objective(trial):
        t1 = time.time()
        stats = {}
        scales, lambdas, eta = params(trial)
        c = pool.get()
        try:
            tb = beta                                      # local --search-gamma: pi = beta_raw^gamma / mean per trial
            if a.search_gamma:
                tb = IS.anbr_beta(beta_raw, trial.suggest_float("gamma", a.search_gamma[0], a.search_gamma[1]))
            vec = build_vector(a.inner, c.anchor, c.pre, c.place, scales, lambdas, eta, a.nb_iters, beta=tb, stats=stats)
            mean, accs = c.score(vec)
            del vec
        finally:
            pool.put(c)
        trial.set_user_attr("accs", accs)
        if stats:
            trial.set_user_attr("inner_stats", stats)
        best = max(mean, study.best_value if study.best_trials else -1)
        print(f"[trial {trial.number}] val mean={mean:.2f} ({time.time() - t1:.1f}s) best={best:.2f}"
              + (f" gpu={c.device}" if a.n_jobs > 1 else ""), flush=True)
        return mean

    study.optimize(objective, n_trials=max(a.trials - len(done), 0), gc_after_trial=True, n_jobs=a.n_jobs)
    best = study.best_trial
    scales, lambdas = params_of(best.params)
    res["best"] = {"trial": best.number, "val_mean": best.value, "val_accs": best.user_attrs.get("accs"), "params": best.params}
    eta = float(best.params.get("nb_eta", a.nb_eta)) if a.inner in IS.ETA_INNERS else None
    if a.inner in IS.ETA_INNERS:
        res["nb"] = {"eta": eta, "eta_searched": bool(search_eta), "iters": a.nb_iters}
    if a.search_gamma:                                     # local: final model with the best trial's gamma
        g_best = float(best.params["gamma"])
        beta = IS.anbr_beta(beta_raw, g_best)
        res["gt"].update({"gamma": g_best, "gamma_searched": list(a.search_gamma), "beta": dict(zip(tasks, beta))})
    res["trace"] = [t.value for t in study.trials if t.value is not None]
    res["n_complete"] = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    dump()

    stats = {}
    vec = build_vector(a.inner, anchor, pre, place, scales, lambdas, eta, a.nb_iters, beta=beta, stats=stats)
    sd = save_model(out, ptm_sd, ptm_dev, vec, anchor_sd, meta_of(f"reforge_{a.setting}_{a.inner}", best.params))
    res["inner_stats_final"] = stats
    dump()                                                # (reforge_fb drops inner_stats_final with --no-test)
    del vec, pre, ctxs, ctx0, model, cache, ptm_dev, anchor
    pool = None
    torch.cuda.empty_cache()
    if a.no_test:
        return
    rep = test_eval(tasks, sd, device, "refine")
    rep["selected"] = {"params": best.params, "val_avg": best.value / 100, "anchor_val_avg": res["anchor_val_mean"] / 100,
                       "selection": f"ReForge BO (inner {a.inner}), mean val accuracy, <={C.VAL_CAP} val images/task"}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    res["test_average"] = rep["average"]["accuracy"]
    dump()
    print("test average", rep["average"]["accuracy"], flush=True)


def _floats(s):
    v = [float(x) for x in s.split(",")]
    assert len(v) == 2 and v[0] <= v[1], s
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("anchor")
    pa.add_argument("n", choices=["8", "14", "20", "50", "100"])
    pa.add_argument("method", choices=["regmean", "iso_cts", "lot", "wudi"],
                    help="lot / wudi: references of the reweighting-transfer batches (reweight_transfer.py)")
    pa.add_argument("--root", default="reforge", help="RUNS/<n>/<root>/anchor_<method>")
    pa.add_argument("--params", default=None, help="JSON hyper-parameters instead of the val-selected ones")
    pa.add_argument("--merged", default=None, help="merged task-vector safetensors (store or vision_model keys)")
    pa.add_argument("--scale", type=float, default=None,
                    help="default: the selection's lambda (iso_cts scaling_factor / regmean 1); ignored for kind theta")
    pa.add_argument("--regmean-positions", default=None, help="json {task: positions} or dir of <task>.json")
    pa.add_argument("--out", default=None)
    pa.add_argument("--no-test", action="store_true")
    ps = sub.add_parser("score")
    ps.add_argument("n", choices=["8", "14", "20", "50", "100"])
    ps.add_argument("--anchor-dir", required=True)
    ps.add_argument("--out", required=True, help="json output file")
    pr = sub.add_parser("refine")
    pr.add_argument("n", choices=["8", "14", "20", "50", "100"])
    pr.add_argument("--anchor-dir", required=True)
    pr.add_argument("--setting", choices=["free", "assisted"], required=True)
    pr.add_argument("--inner", choices=IS.INNERS, default="sum")
    pr.add_argument("--nb-eta", type=float, default=0.05)
    pr.add_argument("--nb-iters", type=int, default=8)
    pr.add_argument("--nb-search-eta", action="store_true", help="search one global eta in [1e-3, 10] (log) with BO")
    pr.add_argument("--beta-file", default=None, help="measure_pp.py output or json {task: beta} (anbr, bsum)")
    pr.add_argument("--gamma", type=float, default=1.0)
    pr.add_argument("--search-gamma", type=_floats, default=None,
                    help="local: search gamma uniformly in LO,HI with BO (16th variable; beta inners; warm trial at --gamma)")
    pr.add_argument("--fixed-params", default=None, help="json / file: build + score val only for these params")
    pr.add_argument("--fixed-save", action="store_true", help="with --fixed-params: save entry 0 as anchor.pt + meta.json")
    pr.add_argument("--fixed-save-all", action="store_true",
                    help="local: with --fixed-params: save every entry's model as O/e<i>_<label>/anchor.pt + meta.json")
    pr.add_argument("--ref-dir", default=None,
                    help="local (Table 3): with --fixed-params: reference R (its anchor.pt = deployed model) at which "
                         "inner nsumr evaluates d_t and whose unit a residual fallback keeps; measure files on R accepted")
    pr.add_argument("--out", required=True)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--trials", type=int, default=200)
    pr.add_argument("--shot", type=int, default=128)
    pr.add_argument("--scale-range", type=_floats, default=[1.0, 1.3])
    pr.add_argument("--lambda-range", type=_floats, default=[1e-4, 1.0])
    pr.add_argument("--workers", type=int, default=8)
    pr.add_argument("--no-test", action="store_true")
    pr.add_argument("--gpu-reserve", type=float, default=16, help="GiB kept free for activations / solver temporaries")
    pr.add_argument("--n-jobs", type=int, default=1, help="> 1: parallel trials on that many GPUs (not reproducible)")
    pr.add_argument("--nb-store", choices=["pinned", "host", "memmap"], default="pinned",
                    help="host storage of V_t / G_t that do not fit the GPU budget (non-sum inners)")
    pr.add_argument("--nb-store-dir", default=None, help="directory of the --nb-store memmap files (local disk)")
    pr.add_argument("--precompute-check", action="store_true", help="log layer-0 closed forms vs reforge_core (sum)")
    a = p.parse_args(argv)
    {"anchor": cmd_anchor, "score": cmd_score, "refine": cmd_refine}[a.cmd](a)


if __name__ == "__main__":
    main()
