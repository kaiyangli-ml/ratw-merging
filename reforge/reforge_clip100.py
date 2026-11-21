#!/usr/bin/env python3
"""ReForge DF / DA on the clip100 ViT-L/14 checkpoints, with an ISO-CTS anchor (one study per setting and mode).

Anchor: ISO-CTS (common_space_fraction chosen on val, anchor_frac.json) scaled by alpha* = argmax over alpha in
{0, 0.05, ..., 2.0} of the mean val-subset accuracy. ReForge exactly as in the original ReForge implementation (link withheld for anonymity)
(vit/scripts/bo/bo_optimize_iso_c_anchor_{datafree,assisted}.py, inner loss "sum", param_mode segmented15):
  - per module, U = closed form with the anchor as the regularization target (DF: task-vector Grams / ||V_t||^2;
    DA: trace-normalized input-activation Grams of the fine-tuned models on 128 train images, gamma_mix = 0);
  - search space: scale_{first,mid,last} in [1, 1.3], lambda_{segment}_{attn_in,attn_out,mlp_fc,mlp_proj} in [1e-4, 1] (log);
  - Optuna XiGPSampler(seed 0, 10 startup trials, EI xi 0), first trial = scales 1.0 and lambdas 1e-3, 200 complete trials;
  - objective = mean accuracy over the setting's tasks on the fixed val subsets (the same ones used for every method here).
Then the best configuration is evaluated on the full test splits (and the anchor too, for reference).
Usage: reforge_clip100.py <setting> <df|da> <gpu,gpu,...> [trials]
"""
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import optuna
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from common import WORK, clip_parts, eval_split, eval_val, heads, set_vision, settings, val_cache
from optuna_xi_gp_sampler import XiGPSampler
import reforge_core as rc

ALPHAS = [round(0.05 * i, 2) for i in range(41)]
S_MIN, S_MAX, L_MIN, L_MAX = 1.0, 1.3, 1e-4, 1.0


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def wait_for(cond, what):
    while not cond():
        log(f"waiting for {what}"); time.sleep(120)


def main(setting, mode, gpus, trials=200):
    out = WORK / "reforge" / setting / mode
    out.mkdir(parents=True, exist_ok=True)
    tasks = settings()[setting]
    man = json.loads((WORK / "tv/manifest.json").read_text())
    rows = [man["tasks"].index(t) for t in tasks]
    tag = json.loads((WORK / "anchor_frac.json").read_text())[setting]["tag"]
    adir = WORK / "results/val" / setting / "iso_cts" / tag
    wait_for(lambda: all((adir / f"lam{a:g}.json").exists() for a in ALPHAS), f"anchor alpha grid {setting}/{tag}")
    if mode == "da":
        wait_for(lambda: all((WORK / "sigmas128" / f"{t}.safetensors").exists() for t in tasks), "DA sigmas (128 shots)")
    aval = {a: json.loads((adir / f"lam{a:g}.json").read_text())["mean"] for a in ALPHAS}
    alpha = max(ALPHAS, key=lambda a: (aval[a], -a))
    log(f"setting={setting} mode={mode} tasks={len(tasks)} anchor=iso_cts/{tag} alpha*={alpha} (val {100 * aval[alpha]:.2f})")
    theta0 = torch.load(WORK / "tv/pretrained.pt")
    iso = load_file(str(WORK / "merged" / setting / "iso_cts" / f"{tag}.safetensors"))
    anchor = {k: alpha * v for k, v in iso.items()}

    # ---- precompute S_G, S_VG per module (on the first GPU), check against the verbatim ReForge functions
    dev0 = f"cuda:{gpus[0]}"
    sig = [safe_open(str(WORK / "sigmas128" / f"{t}.safetensors"), "pt") for t in tasks] if mode == "da" else None
    pre, checks = {}, []
    for name, mtype, layer, keys in rc.modules():
        V = torch.cat([torch.from_numpy(np.ascontiguousarray(np.load(WORK / "tv" / f"{k}.npy", mmap_mode="r")[rows])) for k in keys], dim=1).to(dev0)
        M0 = torch.cat([anchor[k] for k in keys], dim=0).to(dev0)
        sg = [s.get_tensor(rc.gram_key(mtype, layer)) for s in sig] if sig else None
        S_G, S_VG = rc.precompute(V, mode, sigmas=sg)
        if layer == 0:
            for lam in (1e-3, 0.1):
                mine = rc.solve(S_G, S_VG, M0, lam).cpu()
                Vd, Md = V.double(), M0.double()           # verbatim ReForge functions, same inputs, float64
                ref = (rc.ref_df(Vd, Md, lam, device=dev0) if mode == "df"
                       else rc.ref_da(Vd, [x.double() for x in sg], Md, lam, 0.0, device=dev0)).float()
                checks.append((name, lam, float((mine - ref).norm() / ref.norm().clamp_min(1e-30))))
        pre[name] = (S_G.cpu(), S_VG.cpu(), M0.double().cpu(), mtype, layer, keys, [anchor[k].shape[0] for k in keys])
        del V, S_G, S_VG
    log(f"precompute check vs ReForge reference (rel. error): {checks}")
    assert max(c[2] for c in checks) < 1e-4, checks
    (out / "precompute_check.json").write_text(json.dumps(checks, indent=1))
    per_gpu = {g: {n: (a.to(f"cuda:{g}"), b.to(f"cuda:{g}"), m.to(f"cuda:{g}")) for n, (a, b, m, *_) in pre.items()} for g in gpus}
    hd = {g: heads(f"cuda:{g}") for g in gpus}
    for g in gpus:                                         # load one CLIP per GPU before the threads start
        clip_parts(f"cuda:{g}")
    for t in tasks:
        val_cache(t)                                       # load once into memory (memoized)

    def build(g, scales, lambdas):
        vec = {k: v.clone() for k, v in anchor.items()}
        for name, (_, _, _, mtype, layer, keys, sizes) in pre.items():
            S_G, S_VG, M0 = per_gpu[g][name]
            U = rc.solve(S_G, S_VG, M0, lambdas[rc.segment_of_layer(layer)][mtype]).cpu()
            for k, part in zip(keys, torch.split(U, sizes, dim=0)):
                vec[k] = part
        for k in vec:                                      # segment scale on every parameter of the layer
            m = rc.LAYER_RE.match(k)
            if m:
                vec[k] = vec[k] * scales[rc.segment_of_layer(int(m.group(1)))]
        return {k: theta0[k] + vec[k] for k in theta0}

    gq = queue.Queue()
    for g in gpus:
        gq.put(g)

    def objective(trial):
        scales = {s: trial.suggest_float(f"scale_{s}", S_MIN, S_MAX) for s in rc.SEGMENTS}
        lambdas = {s: {m: trial.suggest_float(f"lambda_{s}_{m}", L_MIN, L_MAX, log=True) for m in rc.MODULE_TYPES}
                   for s in rc.SEGMENTS}
        g = gq.get()
        try:
            sd = build(g, scales, lambdas)
            clip = set_vision(sd, f"cuda:{g}")          # each GPU is used by one trial at a time (gpu queue)
            acc = eval_val(clip, tasks, hd[g], device=f"cuda:{g}")
            score = float(np.mean(list(acc.values())))
            log(f"trial {trial.number} gpu{g} val {100 * score:.2f}")
            return score
        finally:
            gq.put(g)

    storage = f"sqlite:///{out / 'optuna.db'}"
    study = optuna.create_study(direction="maximize", sampler=XiGPSampler(seed=0, n_startup_trials=10, ei_xi=0.0),
                                storage=storage, study_name=f"reforge_{mode}_{setting}", load_if_exists=True)
    if not study.get_trials(deepcopy=False):
        study.enqueue_trial({**{f"scale_{s}": 1.0 for s in rc.SEGMENTS},
                             **{f"lambda_{s}_{m}": 1e-3 for s in rc.SEGMENTS for m in rc.MODULE_TYPES}})
    done = lambda st: sum(t.state == optuna.trial.TrialState.COMPLETE for t in st.get_trials(deepcopy=False))

    def stop(st, _t):
        if done(st) >= trials:
            st.stop()

    if done(study) < trials:
        study.optimize(objective, n_trials=None, n_jobs=len(gpus), callbacks=[stop])
    bp = study.best_params
    scales = {s: bp[f"scale_{s}"] for s in rc.SEGMENTS}
    lambdas = {s: {m: bp[f"lambda_{s}_{m}"] for m in rc.MODULE_TYPES} for s in rc.SEGMENTS}
    log(f"best val {100 * study.best_value:.2f} after {done(study)} trials: {bp}")

    # ---- full test of the best ReForge model and of the anchor, tasks spread over the GPUs
    def test_all(sd, label):
        res, tq = {}, queue.Queue()
        for t in tasks:
            tq.put(t)

        def run(g):
            local = set_vision(sd, f"cuda:{g}")
            while True:
                try:
                    t = tq.get_nowait()
                except queue.Empty:
                    return
                res[t] = eval_split(local, t, hd[g], "test", device=f"cuda:{g}", workers=4)
        ths = [threading.Thread(target=run, args=(g,)) for g in gpus]
        [th.start() for th in ths]; [th.join() for th in ths]
        log(f"{label} test mean {100 * np.mean(list(res.values())):.2f}")
        return res

    best_test = test_all(build(gpus[0], scales, lambdas), "reforge")
    anchor_test = test_all({k: theta0[k] + anchor[k] for k in theta0}, "anchor")
    result = {"setting": setting, "mode": mode, "tasks": tasks, "anchor": {"method": "iso_cts", "tag": tag, "alpha": alpha,
              "alpha_grid_val": aval, "test": anchor_test, "test_mean": float(np.mean(list(anchor_test.values())))},
              "best_val_mean": study.best_value, "best_params": bp, "complete_trials": done(study),
              "test": best_test, "test_mean": float(np.mean(list(best_test.values()))),
              "reforge_repo": "original ReForge implementation (link withheld for anonymity)", "precompute_check": checks}
    (out / "final_result.json").write_text(json.dumps(result, indent=1))
    log(f"FINAL {setting} {mode}: anchor test {100 * result['anchor']['test_mean']:.2f} -> ReForge test {100 * result['test_mean']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]) if len(sys.argv) > 4 else 200)
