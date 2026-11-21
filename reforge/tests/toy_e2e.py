#!/usr/bin/env python3
"""CPU toy run of the WHOLE job DAG (pipeline.py: baselines + ReForge, batches 1-3) on a tiny randomly initialised
CLIP with the L/14 layer count (24), fake package-shaped data and fake experts. No download, no GPU, no real data.
It checks the wiring, not numbers: every job of the plan finishes with rc 0 through the real entry points and the real
runner (several runner processes sharing one WORK through the claim directory), and the outputs obey the protocol.

Setup (under --root, default a new temp dir):
  model/   CLIPModel(vision: 24 layers, width 64, 64x64 images, patch 8 = 65 tokens; text: 2 layers) + CLIPProcessor
           (tokenizer from the local HF cache of openai/clip-vit-base-patch32, image size 64)  -> MB_MODEL_ID
           (FusionBench iso_cts needs min(shape) of every 2-D key large enough for T = 20 task subspaces; with width
           32 / 17 tokens its common-space index goes negative at csf 0.4, which cannot happen at L/14: 257 / 1024)
  pkg/     data/<task>/toy_224.npz, splits/<task>/{train,val,test}.npy + report.json, classes/<task>.json for the 100
           v3 tasks (images only for the 20-task set)                                   -> MB_DATA_ROOT
  ckpts/   20 experts = theta_0 + 0.02 N(0, 1) (+ result.json)                         -> MB_CKPT_ROOT
  work/    MB_WORK;  results/  MB_RUNS (outside WORK on purpose: nothing may be written to WORK/runs)
Environment of the jobs: BACKBONE=l14 MB_DATA=v3 MB_DEVICE=cpu MB_BO_TRIALS=<--trials> HF offline.
Checks after the run (exit 0 iff all pass): all planned jobs rc 0; nothing under WORK/runs; anchors torch.equal the
evaluated tuned models (meta equals_tuned_model) and RegMean positions verified; DA positions = the reforge_fb rule
with the chain's RegMean positions banned (recomputed); measure / round-measure / shuffle files and the beta chain
checks; every refine has result.json (n_complete = trials, 3 x for *_bo600) + report.json + anchor.pt; unscaled runs have scale 1;
no NB / NBeta run; pipeline.py summary and pack work.

  PYTHONNOUSERSITE=1 <env>/bin/python tests/toy_e2e.py [--runners 8] [--trials 12]
      [--batch 1,2,3] [--sets 20] [--root DIR] [--max-hours 3]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
os.environ.setdefault("MB_CONTROL_SETS", "20")   # the toy runs n = 20: put the n = 100-only controls / seeds there
os.environ.setdefault("MB_SEED_SETS", "20")

MB = Path(__file__).resolve().parents[1]
OVERLAY = os.environ.get("MB_PYOVERLAY", "")     # optuna for the reference environment
RES = []


def check(name, ok, info=""):
    RES.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}"[:2000], flush=True)


# ------------------------------------------------------------------------------------------------ setup
def make_model(root):
    import torch
    from transformers import CLIPConfig, CLIPModel, CLIPProcessor
    torch.manual_seed(0)
    cfg = CLIPConfig(text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                      max_position_embeddings=77),
                     vision_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=24, num_attention_heads=2,
                                        image_size=64, patch_size=8),
                     projection_dim=16)
    m = CLIPModel(cfg).eval()
    d = root / "model"
    m.save_pretrained(d)
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")      # local HF cache (HF_HUB_OFFLINE=1)
    proc.image_processor.size = {"shortest_edge": 64}
    proc.image_processor.crop_size = {"height": 64, "width": 64}
    proc.save_pretrained(d)
    return d


def make_data(root, sets, img_tasks):
    import numpy as np
    sys.path.insert(0, str(MB))
    import config as C
    from fusion_bench.tasks.clip_classification import get_classnames_and_templates
    pkg = root / "pkg"
    rng = np.random.default_rng(0)
    for t in sets["100"]:
        if C.is_fb20(t):
            ncls = len(get_classnames_and_templates(C.fb_name(t))[0])
        else:
            ncls = 3
            (pkg / "classes").mkdir(parents=True, exist_ok=True)
            (pkg / "classes" / f"{t}.json").write_text(json.dumps(
                {"classnames": [f"{t} class {i}" for i in range(ncls)], "templates": ["a photo of a {}.", "an image of {}."]}))
        if t not in img_tasks:
            continue
        n_tr = 120 if t == "kmnist" else 400                       # kmnist: fewer train images than DA + RegMean need
        n_val, n_te = 12, 8
        tr_x = rng.integers(0, 256, size=(n_tr + n_val, 16, 16, 3), dtype=np.uint8)
        tr_y = rng.integers(0, ncls, size=n_tr + n_val)
        te_x = rng.integers(0, 256, size=(n_te, 16, 16, 3), dtype=np.uint8)
        te_y = rng.integers(0, ncls, size=n_te)
        dd, sd = pkg / "data" / t, pkg / "splits" / t
        dd.mkdir(parents=True, exist_ok=True)
        sd.mkdir(parents=True, exist_ok=True)
        np.savez(dd / "toy_224.npz", train_images=tr_x, train_labels=tr_y, test_images=te_x, test_labels=te_y)
        perm = rng.permutation(n_tr + n_val)
        np.save(sd / "train.npy", np.stack([np.zeros(n_tr, np.int64), np.sort(perm[:n_tr])], 1))
        np.save(sd / "val.npy", np.stack([np.zeros(n_val, np.int64), np.sort(perm[n_tr:])], 1))
        np.save(sd / "test.npy", np.stack([np.zeros(n_te, np.int64), np.arange(n_te)], 1))
        (sd / "report.json").write_text(json.dumps({"val_rows_from": "train", "shards": {"train": [], "test": []}}))
    return pkg


def make_experts(root, model_dir, tasks):
    import torch
    from transformers import CLIPVisionModel
    base = CLIPVisionModel.from_pretrained(model_dir)
    sd0 = base.state_dict()
    g = torch.Generator().manual_seed(1)
    for i, t in enumerate(tasks):
        m = CLIPVisionModel.from_pretrained(model_dir)
        m.load_state_dict({k: v + 0.02 * torch.randn(v.shape, generator=g) for k, v in sd0.items()})
        d = root / "ckpts" / t
        m.save_pretrained(d / "vision_model")
        (d / "result.json").write_text(json.dumps({"task": t, "zero_shot": {"val": 0.3, "test": 0.3},
                                                   "final": {"val": 0.8 + 0.005 * i, "test": 0.8 + 0.005 * i}}))
    return root / "ckpts"


# ------------------------------------------------------------------------------------------------ verification
def verify(env, batches, sets, trials):
    os.environ.update(env)
    sys.path.insert(0, str(MB))
    import numpy as np
    import torch
    import baselines_jobs as B
    import config as C
    import merge_job as MJ
    import pipeline as PL
    import reforge_pp as RP
    jobs = PL.plan(batches, sets, "sets")
    done = B.done_state()
    shards = int(os.environ.get("MB_WUDI_SHARDS", "1"))
    if shards > 1:
        check(f"WUDI ran as {shards} key shards + assemble", any(j["id"].endswith(f"_s{shards - 1}of{shards}") for j in jobs)
              and any(j["id"].endswith("_assemble") for j in jobs))
    bad = [j["id"] for j in jobs if not done.get(j["id"], "").startswith("rc=0")]
    check(f"all {len(jobs)} planned jobs finished with rc 0", not bad, f"not ok: {bad[:20]}")
    kinds = PL.counts(jobs)
    print("job counts", kinds, flush=True)
    check("nothing written to WORK/runs (all results under MB_RUNS)", not (C.WORK / "runs").exists() and C.RUNS != C.WORK / "runs")
    edges = sorted(str(p.relative_to(C.RUNS)) for p in C.RUNS.glob("*/tuned_*/edge.json"))
    print("edge rules triggered:", edges, flush=True)
    store0 = torch.load(C.WORK / "tv" / "pretrained.pt")
    for n in sets:
        tasks = C.task_sets()[n]
        for m in PL.anchors():
            ad = PL.anchor_dir(n, m)
            meta = json.loads((ad / "meta.json").read_text())
            sel = json.loads((B.tuned_dir(n, m) / "selected.json").read_text())
            tensors, kind, _ = MJ.load_merged(n, sel["merge"]["mdir"], sel["merge"]["tag"])
            ev = C.to_hf_keys(MJ.model_state(store0, tensors, kind, sel["merge"]["lambda"]))
            an = torch.load(ad / "anchor.pt")
            check(f"n={n} anchor_{m}: torch.equal the evaluated tuned model {sel['merge']} (meta {meta['equals_tuned_model']})",
                  meta["equals_tuned_model"] is True and set(an) == set(ev) and all(torch.equal(an[k], ev[k]) for k in ev))
            if m == "regmean":
                k = sel["params"]["num_regmean_examples"]
                gp = {t: json.loads((C.WORK / "grams" / f"n{k}" / f"{t}.json").read_text())["positions"] for t in tasks}
                check(f"n={n} anchor_regmean: positions = grams/n{k} records, verified",
                      meta["regmean_positions_verified"] and all(meta["regmean_train_indices"][t] == sorted(gp[t]) for t in tasks))
        rd = C.RUNS / n / "reforge"
        runs = [j for j in jobs if j["kind"] == "refine" and j["n"] == n]
        for j in runs:
            d = Path(j["argv"][j["argv"].index("--out") + 1])
            res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
            ok = (res.get("n_complete") == (3 * trials if d.name.endswith("_bo600") else trials) and (d / "report.json").exists() and (d / "anchor.pt").exists()
                  and "average" in json.loads((d / "report.json").read_text()))
            if not ok:
                check(f"n={n} {d.name}: result.json (n_complete={res.get('n_complete')}) + report.json + anchor.pt", False)
                continue
            meta = json.loads((d / "meta.json").read_text())
            used = meta["regmean_train_indices"]
            if j["setting"] == "assisted":
                good = True
                for t, v in res["da_first_indices"].items():
                    idx, ov = RP.da_positions(v["n_train"], used.get(t, []), 128)
                    good &= v["positions"] == idx and v["overlap_with_regmean"] == ov
                    if ov == 0:
                        good &= not (set(idx) & set(used.get(t, [])))
                check(f"n={n} {d.name}: DA positions = reforge_fb rule with the chain's RegMean positions banned "
                      f"(overlap {sum(v['overlap_with_regmean'] for v in res['da_first_indices'].values())})", good)
            if "_s1_" in d.name or "SUM_s1" in d.name:
                check(f"n={n} {d.name}: unscaled (all scale_* == 1)",
                      all(res["best"]["params"][f"scale_{s}"] == 1.0 for s in C.SEGMENTS))
            if j["inner"] in ("anbr", "bsum", "nsum"):
                src = res["gt"]["measure_sources"]["beta"]
                # shuffles carry no anchor; beta kept at measure_1a (gamma 0 chains, beta frozen) -> an ancestor from r2
                # on; all others (incl. anchor-error, which keeps measure_1a's anchor): the run's own anchor
                frozen = any(x in d.name for x in ("bfz_r2", "bfz_r3", "NSUMg0_r2", "NSUMg0_r3", "_staleb"))
                want = None if "shuf" in d.name else (not frozen)
                check(f"n={n} {d.name}: beta source accepted ({Path(src['path']).name}, "
                      f"anchor_is_run_anchor={src.get('anchor_is_run_anchor')})", src.get("anchor_is_run_anchor") is want)
            if j["inner"] == "anbr":
                check(f"n={n} {d.name}: eta searched", "nb_eta" in res["best"]["params"])
            if d.name.endswith("_bo600"):
                check(f"n={n} {d.name}: 3 x the BO trials", res.get("n_complete") == 3 * trials,
                      f"n_complete {res.get('n_complete')}")
        check(f"n={n}: {len(runs)} refine runs checked, no NB / NBeta directory",
              not [p for p in rd.glob("*") if "NB" in p.name and "ANBR" not in p.name])
        for m in PL.anchors():
            f = PL.measure_file(n, m)
            rec = json.loads(f.read_text())
            check(f"n={n} measure_1a {m}: 20 betas, mean 1, anchor = anchor_{m}",
                  len(rec["beta"]) == len(tasks) and abs(np.mean(list(rec["beta"].values())) - 1) < 1e-9
                  and Path(rec["anchor_dir"]) == PL.anchor_dir(n, m).resolve())
            for S, _ in PL.SETTINGS:
                for tag, base in (("nsum0.5", "NSUMg0.5"), ("nsum1", "NSUMg1"), ("bsum0.5", "BSUMg0.5"),
                                  *[(f"nsum0.5_seed{sd}", f"NSUMg0.5_seed{sd}") for sd in PL.SEEDS]):
                    for k in (1, 2):
                        rf = PL.round_measure_dir(n, m, S, k, tag) / f"{n}_{m}.json"
                        if rf.exists():
                            r = json.loads(rf.read_text())
                            want = PL.reforge_dir(n, f"{m}_{S}_{base}" + ("" if k == 1 else f"_r{k}")).resolve()
                            check(f"n={n} round measure {m} {S} {tag} r{k}: measured at {want.name}",
                                  Path(r["anchor_dir"]) == want)
            if 3 in batches and n in PL.CONTROL_SETS:
                check(f"n={n} beta shuffles {m}: perm1..3",
                      all(PL.shuffle_file(n, m, k).exists() for k in PL.SHUFFLE_KS))
    env2 = {**os.environ}
    r = subprocess.run([sys.executable, str(MB / "pipeline.py"), "summary", "--sets", ",".join(sets)], env=env2,
                       capture_output=True, text=True, cwd=str(MB))
    s = (C.RUNS / "SUMMARY.md").read_text() if (C.RUNS / "SUMMARY.md").exists() else ""
    nrf = sum(1 for j in jobs if j["kind"] == "refine")
    check(f"pipeline.py summary: SUMMARY.md lists every refine run ({nrf})", r.returncode == 0 and
          all(f"| {Path(j['argv'][j['argv'].index('--out') + 1]).name} |" in s for j in jobs if j["kind"] == "refine"),
          r.stderr[-1500:])
    out = C.WORK.parent / "pack.tar.gz"
    r = subprocess.run([sys.executable, str(MB / "pipeline.py"), "pack", "--out", str(out)], env=env2,
                       capture_output=True, text=True, cwd=str(MB))
    import tarfile
    names = tarfile.open(out).getnames() if out.exists() else []
    check(f"pipeline.py pack: {len(names)} files, no weights", r.returncode == 0 and names and
          not [x for x in names if x.endswith((".pt", ".safetensors", ".npy"))], r.stderr[-1500:])


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--runners", type=int, default=8)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--batch", default="1,2,3,4")
    ap.add_argument("--sets", default="20")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--wudi-shards", type=int, default=1, help="MB_WUDI_SHARDS of the jobs (sharded WUDI + assemble)")
    ap.add_argument("--host-mem-gb", default=None, help="MB_HOST_MEM_GB of the runners (host-RAM gate)")
    ap.add_argument("--split-pool", default=None,
                    help="regex: 2 runners get --only REGEX, the others --only '^(?!REGEX)' (two runner pools)")
    a = ap.parse_args()
    root = Path(a.root or tempfile.mkdtemp(prefix="toy_e2e_")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    sets = a.sets.split(",")
    batches = [int(b) for b in a.batch.split(",")]
    env = {"BACKBONE": "l14", "MB_DATA": "v3", "MB_DEVICE": "cpu", "MB_MODEL_ID": str(root / "model"),
           "MB_DATA_ROOT": str(root / "pkg"), "MB_CKPT_ROOT": str(root / "ckpts"), "MB_WORK": str(root / "work"),
           "MB_RUNS": str(root / "results"), "MB_BO_TRIALS": str(a.trials), "MB_PYOVERLAY": OVERLAY,
           "MB_VAL_CHUNK": "40", "MB_TEST_CHUNK": "20", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONNOUSERSITE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "MB_CLAIM_STALE": "600", "MB_WUDI_SHARDS": str(a.wudi_shards),
           "MB_CONTROL_SETS": os.environ["MB_CONTROL_SETS"], "MB_SEED_SETS": os.environ["MB_SEED_SETS"]}
    if a.host_mem_gb:
        env.update({"MB_HOST_MEM_GB": a.host_mem_gb, "MB_LOCAL_STATE": str(root / "localstate")})
    print("root", root, flush=True)
    t0 = time.time()
    if not a.verify_only:
        os.environ.update({k: v for k, v in env.items() if k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")})
        if not (root / "model" / "config.json").exists():
            make_model(root)
        os.environ.update(env)
        sys.path.insert(0, str(MB))
        import config as C
        ts = C.task_sets()
        img = sorted({t for n in sets for t in ts[n]})
        if not (root / "pkg").exists():
            make_data(root, ts, img)
        if not (root / "ckpts").exists():
            make_experts(root, root / "model", img)
        print(f"setup {time.time() - t0:.0f}s", flush=True)
        procs = []
        logd = root / "runner_logs"
        logd.mkdir(exist_ok=True)
        for i in range(a.runners):
            e = {**os.environ, **env, "MB_RUNNER_ID": f"toy-{i}"}
            only = []
            if a.split_pool:
                only = ["--only", a.split_pool if i < 2 else f"^(?!{a.split_pool})"]
            procs.append(subprocess.Popen(
                [sys.executable, "-W", "ignore", str(MB / "pipeline.py"), "run", "--batch", a.batch, "--sets", a.sets,
                 "--tv-tasks", "sets", "--max-hours", str(a.max_hours), *only], env=e, cwd=str(MB),
                stdout=open(logd / f"runner{i}.log", "a"), stderr=subprocess.STDOUT))
            time.sleep(2)
        rcs = [p.wait() for p in procs]
        print(f"runners exited {rcs} after {time.time() - t0:.0f}s", flush=True)
        check("runners exited 0 (all jobs done)", all(r == 0 for r in rcs), str(rcs))
    verify(env, batches, sets, a.trials)
    n_ok = sum(ok for _, ok in RES)
    print(f"{n_ok}/{len(RES)} checks passed in {time.time() - t0:.0f}s (root {root})", flush=True)
    (root / "toy_e2e_result.json").write_text(json.dumps({"checks": RES, "seconds": round(time.time() - t0)}, indent=1))
    sys.exit(0 if n_ok == len(RES) else 1)


if __name__ == "__main__":
    main()
