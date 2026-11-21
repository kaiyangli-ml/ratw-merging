#!/usr/bin/env python3
"""Per-task measurements of an anchor for ANB-R (port of dataset100/fb/phase1/measure.py, port).

On exactly the val subsets ReForge's BO scores (common.ValCache: <= 1000 val images per task, seed 0) with the same
zero-shot heads and the same scoring code path (bf16 autocast, batch 1024, argmax of the normalised embedding @ head^T,
both TF32 flags off), for every task t:
  a_t   anchor val acc (%)                              (model = pretrained + anchor task vector, as refine loads it)
  I_t   "in-game ideal" val acc (%) on task t: every refined module (per layer q,k,v / out_proj / fc1 / fc2 weight)
        set to V_t = task t's task vector, everything else = the anchor, scale 1
  n_t   #val images; SE_t = 100 sqrt(p (1 - p) / n_t), p = a_t / 100; rho_t = max(I_t - a_t, SE_t)
  per-sample correctness (expert = task t's fine-tuned model, anchor, I-model) as '0'/'1' strings in val-subset order
  k_t   #images the expert gets right and the anchor gets wrong; beta_t = max(k_t, 1) / n_t normalised to mean 1
        (ANB-R, gamma = 1; reforge_pp.py --gamma re-exponentiates and re-normalises)
Layers come from config (12 or 24); experts are loaded one at a time from config.ckpt_dir.

  measure_pp.py <n> <m> [<m> ...] [--anchor-dir D] [--out-dir O]   -> O/<n>_<m>.json  (default O = RUNS/measure_1a)
The anchor is RUNS/<n>/reforge/anchor_<m>/ unless --anchor-dir is given (one method only). The reweighting-transfer
batches (reweight_transfer.py) measure beta at each native method's own reference (regmean / lot / wudi) with
--anchor-dir RUNS/<n>/reweight/ref_<m> --out-dir RUNS/reweight_beta. For the gamma = 0.5 rounds,
beta is re-measured at each round's anchor: measure_pp.py <n> <m> --anchor-dir <round k-1 output> --out-dir <dir>.
Output task keys are data names (config.data_name); reforge_pp.py also reads B/32 files keyed by FusionBench names.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import common as P
import config as C
import reforge_pp as RP
from config import MODEL_ID, NUM_LAYERS


@torch.no_grad()
def score_task(cache, vision, proj, heads, task, bs=1024):
    """common.ValCache.score for one task, per sample (bool tensor on the CPU)."""
    X, Y = cache.data[task]
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(cache.device, non_blocking=True).float()
        with torch.autocast(cache.autocast, dtype=torch.bfloat16):
            e = proj(vision(pixel_values=x).pooler_output)
        e = e.float()
        e = e / e.norm(dim=-1, keepdim=True)
        out.append(((e @ heads[task].T).argmax(1) == Y[i:i + bs]).cpu())
    return torch.cat(out)


def bits(c):
    return "".join("1" if v else "0" for v in c.tolist())


def from_bits(s):
    return torch.tensor([ch == "1" for ch in s], dtype=torch.bool)


def summarize(tasks, accs, corr_anchor, corr_expert, corr_I):
    """measure.py's per-task quantities from the per-sample correctness (bool tensors) and ValCache.score's accs."""
    n_t, a_t, I_t, se, rho, e_acc, k, l, braw = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for t in tasks:
        ca, ce, ci = corr_anchor[t], corr_expert[t], corr_I[t]
        n = int(ca.numel())
        n_t[t] = n
        a_t[t] = accs[t]                                   # ValCache.score's number (== 100 * mean(ca), checked)
        I_t[t] = 100.0 * int(ci.sum()) / n
        e_acc[t] = 100.0 * int(ce.sum()) / n
        pa = a_t[t] / 100.0
        se[t] = 100.0 * math.sqrt(pa * (1.0 - pa) / n)
        rho[t] = max(I_t[t] - a_t[t], se[t])
        k[t] = int((ce & ~ca).sum())
        l[t] = int((ca & ~ce).sum())
        braw[t] = max(k[t], 1) / n
    mb = float(np.mean(list(braw.values())))
    return {"n_t": n_t, "a": a_t, "I": I_t, "I_minus_a": {t: I_t[t] - a_t[t] for t in tasks}, "SE": se, "rho": rho,
            "rho_is_SE": {t: bool(se[t] >= I_t[t] - a_t[t]) for t in tasks},
            "expert_acc": e_acc, "k": k, "anchor_right_expert_wrong": l, "beta_raw": braw,
            "beta": {t: braw[t] / mb for t in tasks},
            "correct": {"expert": {t: bits(corr_expert[t]) for t in tasks},
                        "anchor": {t: bits(corr_anchor[t]) for t in tasks},
                        "I_model": {t: bits(corr_I[t]) for t in tasks}}}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("n", choices=["8", "14", "20", "50", "100"])
    p.add_argument("methods", nargs="+", choices=["regmean", "iso_cts", "lot", "wudi"])   # lot / wudi: --anchor-dir only
    p.add_argument("--anchor-dir", default=None)
    p.add_argument("--out-dir", default=str(C.RUNS / "measure_1a"))
    a = p.parse_args(argv)
    assert a.anchor_dir is None or len(a.methods) == 1
    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    P.set_precision("valcache")                           # as reforge_fb.cmd_refine: both TF32 flags off
    t0 = time.time()
    tasks = C.task_sets()[a.n]
    device = torch.device(C.DEVICE0)
    from transformers import CLIPVisionModel
    ptm_sd = RP.pretrained_sd()
    fkeys = [k for k, v in ptm_sd.items() if v.is_floating_point()]
    heads = P.heads(device, tasks)
    proj = P.clip_parts(device)[0].visual_projection
    cache = P.ValCache(tasks, device)
    model = CLIPVisionModel.from_pretrained(MODEL_ID).to(device).eval()
    ptm_dev = {k: v.to(device) for k, v in ptm_sd.items()}

    def load(vec):                                        # reforge_fb.cmd_refine's load
        model.load_state_dict({k: ptm_dev[k] + vec[k] if k in vec else ptm_dev[k] for k in ptm_dev})
        return model

    refined = [k for l in range(NUM_LAYERS) for ks in RP.module_keys(l).values() for k in ks]
    anchors = {}
    for m in a.methods:
        src = Path(a.anchor_dir) if a.anchor_dir else RP.RUNS / a.n / "reforge" / f"anchor_{m}"
        meta_f = src / "meta.json"
        if meta_f.exists():
            RP.check_backbone(json.loads(meta_f.read_text()), src)
        anchor_sd = torch.load(src / "anchor.pt", map_location="cpu")
        anchor = {k: (anchor_sd[k].float() - ptm_sd[k]).to(device) for k in fkeys}
        del anchor_sd
        load(anchor)
        mean, accs = cache.score(model.vision_model, proj, heads)
        corr = {t: score_task(cache, model.vision_model, proj, heads, t) for t in tasks}
        same = {t: abs(100.0 * int(corr[t].sum()) / int(corr[t].numel()) - accs[t]) for t in tasks}
        print(f"[anchor {m}] {src}: val mean {mean:.4f}; per-sample vs ValCache.score max |diff| {max(same.values()):.3g}",
              flush=True)
        anchors[m] = {"dir": str(src.resolve()), "vec": anchor, "accs": accs, "corr": corr, "mean": mean,
                      "per_sample_vs_score_max_abs_diff": max(same.values())}

    expert_corr, I_corr = {}, {m: {} for m in a.methods}
    for j, task in enumerate(tasks):
        ft = RP.load_expert(task)
        model.load_state_dict({k: v.to(device) for k, v in ft.items()})
        expert_corr[task] = score_task(cache, model.vision_model, proj, heads, task)
        tv = {k: (ft[k].float() - ptm_sd[k]).to(device) for k in refined}
        for m in a.methods:
            vec = dict(anchors[m]["vec"])
            vec.update(tv)
            load(vec)
            I_corr[m][task] = score_task(cache, model.vision_model, proj, heads, task)
        del ft, tv
        print(f"[{j + 1}/{len(tasks)}] {task}: expert {100 * float(expert_corr[task].float().mean()):.2f} "
              + " ".join(f"I_{m} {100 * float(I_corr[m][task].float().mean()):.2f} a_{m} {anchors[m]['accs'][task]:.2f}"
                         for m in a.methods), flush=True)

    for m in a.methods:
        A = anchors[m]
        rec = {"n": a.n, "method": m, "anchor_dir": A["dir"], "variant": C.VARIANT, "backbone": C.BACKBONE,
               "runs": str(RP.RUNS), "gpu": P.device_name(0), "tasks": tasks,
               "valsub": {"cap": C.VAL_CAP, "seed": C.VAL_SEED, "rule": C.VAL_RULE},
               "anchor_val_mean": A["mean"], "per_sample_vs_score_max_abs_diff": A["per_sample_vs_score_max_abs_diff"]}
        rec.update(summarize(tasks, A["accs"], A["corr"], expert_corr, I_corr[m]))
        chk = {}
        for s in ("DF", "DA"):                            # the r1 runs' anchor_val_accs (same anchor, same val subsets)
            f = RP.RUNS / a.n / "reforge" / f"{m}_{s}_r1" / "result.json"
            if a.anchor_dir is None and f.exists():
                r = json.loads(f.read_text())
                chk[s] = {"gpu": r.get("gpu"), "max_abs_diff": max(abs(r["anchor_val_accs"][t] - rec["a"][t]) for t in tasks)}
        rec["anchor_vs_r1_result_json"] = chk
        rec["seconds"] = round(time.time() - t0)
        path = out_dir / f"{a.n}_{m}.json"
        path.write_text(json.dumps(rec, indent=1))
        rho, k = rec["rho"], rec["k"]
        print(f"[write] {path}  anchor mean {A['mean']:.4f}  rho: min {min(rho.values()):.3f} median "
              f"{float(np.median(list(rho.values()))):.3f} max {max(rho.values()):.3f}; #rho=SE {sum(rec['rho_is_SE'].values())}; "
              f"k: min {min(k.values())} max {max(k.values())}; anchor vs r1 {chk}", flush=True)


if __name__ == "__main__":
    main()
