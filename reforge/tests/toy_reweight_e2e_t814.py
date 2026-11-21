#!/usr/bin/env python3
"""t814 (2026-10-22): copy of toy_reweight_e2e.py for the small sets n = 8, 14 (RegMean / LOT only, no WUDI).
CPU toy run of batches 5-6 only (reweighting transfer; pipeline.py --batch 5,6 --sets 20, closed under its
dependencies: the RegMean / LOT / WUDI baselines of n = 20, references, beta, LOT statistics, screens, HPO with the
test-only small grids, finalize, test chunks, reports, summary). Tiny randomly initialised CLIP (12 layers, width 32,
BACKBONE=b32 so the layer count matches), fake data and 20 fake experts (the setup helpers of tests/toy_e2e.py, which is
NOT run). Checks the wiring through the real entry points and the real runner, not numbers. About 12 minutes on 32
cores (the native WUDI run of the closure, 6400 iterations, dominates); resumable: rerun with the same --root.

    cd merging_benchmark && PYTHONNOUSERSITE=1 <env>/bin/python tests/toy_reweight_e2e.py
        [--runners 10] [--root DIR] [--max-hours 0.25]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
MB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MB / "tests"))
RES = []


def check(name, ok, info=""):
    RES.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info if not ok else ''}"[:2000], flush=True)


def make_model(root):
    import torch
    from transformers import CLIPConfig, CLIPModel, CLIPProcessor
    torch.manual_seed(0)
    cfg = CLIPConfig(text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                      max_position_embeddings=77),
                     vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=12, num_attention_heads=2,
                                        image_size=32, patch_size=8),
                     projection_dim=16)
    d = root / "model"
    CLIPModel(cfg).eval().save_pretrained(d)
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")      # local HF cache (HF_HUB_OFFLINE=1)
    proc.image_processor.size = {"shortest_edge": 32}
    proc.image_processor.crop_size = {"height": 32, "width": 32}
    proc.save_pretrained(d)
    return d


def verify(env, sets):
    os.environ.update(env)
    sys.path.insert(0, str(MB))
    import torch
    import baselines_jobs as B
    import config as C
    import merge_job as MJ
    import pipeline as PL
    import reweight_transfer as RW
    jobs = PL.plan([5, 6], sets, "sets")
    done = B.done_state()
    bad = [j["id"] for j in jobs if not done.get(j["id"], "").startswith("rc=0")]
    check(f"all {len(jobs)} planned jobs (batches 5, 6 + dependencies) finished with rc 0", not bad, f"not ok: {bad[:20]}")
    print("job counts", PL.counts(jobs), flush=True)
    for n in sets:
        tasks = C.task_sets()[n]
        for m in PL.RW_SMALL_METHODS:
            meta = json.loads((RW.ref_dir(n, m) / "meta.json").read_text())
            check(f"{m}: reference == the evaluated tuned_{m} model (equals_tuned_model)", meta["equals_tuned_model"] is True)
            beta = json.loads(RW.beta_file(n, m).read_text())
            check(f"{m}: beta measured at its own reference, {len(beta['beta_raw'])} tasks",
                  Path(beta["anchor_dir"]) == RW.ref_dir(n, m).resolve() and len(beta["beta_raw"]) == len(tasks))
            fd = RW.fixed_dir(n, m)
            res = {v: json.loads((fd / v / "result.json").read_text()) for v in RW.MODES}
            check(f"{m}: fixed screen result.json for 4 variants + weights.json + DONE", (fd / "DONE.json").exists()
                  and all((fd / v / "weights.json").exists() for v in RW.MODES))
            prov = json.loads((fd / "provenance.json").read_text())
            if m == "lot":
                check("lot: all-ones rebuild from the per-task statistics == the native artifact (CPU: exactly 0)",
                      prov["lot_native_rebuild_max_abs_diff"] == 0.0, prov["lot_native_rebuild_max_abs_diff"])
            for v in PL.RW_VARIANTS:
                w = json.loads((fd / v / "weights.json").read_text())["modules"]
                ok = w and all(abs(sum(r["weights"]) / len(r["weights"]) - 1) < 1e-5 for r in w)
                rep = json.loads((C.RUNS / n / RW.fixed_name(m, v) / "report.json").read_text())
                st = MJ.load_merged(n, f"rw_{m}", f"fixed_{v}")
                check(f"{m} {v}: weights mean 1 per module ({len(w)} modules), theta artifact, test report of {len(tasks)} tasks",
                      ok and st[1] == "theta" and len([k for k in rep if k not in ("average", "default")]) == len(tasks)
                      and rep["default"]["merge"]["mdir"] == f"rw_{m}")
            sel = json.loads((B.tuned_dir(n, m) / "selected.json").read_text())
            # HPO
            for v in RW.MODES:
                s = json.loads((C.RUNS / n / RW.hpo_name(m, v) / "selected.json").read_text())
                rep = json.loads((C.RUNS / n / RW.hpo_name(m, v) / "report.json").read_text())
                check(f"{m} HPO {v}: selection ({s['group']}, {json.dumps(s['params'])}) + test report with the selection",
                      rep["selected"]["params"] == s["params"] and len([k for k in rep if k not in ("average", "selected")]) == len(tasks))
            trials = sum(len(json.loads((RW.hpo_dir(n, m, g) / "trials.json").read_text())) for g in RW.hpo_groups(m, True))
            want = {"regmean": 2 * 6 * 2, "lot": 6 * 2, "wudi": 6 * 2}[m]
            check(f"{m} HPO: {trials} candidates scored (small grid: {want})", trials == want)
            if m == "lot":
                s = float(sel["params"]["scaling_factor"])
                tr = json.loads((RW.hpo_dir(n, m, "all") / "trials.json").read_text())
                same = [r for r in tr if r["mode"] == "baseline" and r["params"]["scaling_factor"] == s]
                if same:
                    check("lot: HPO baseline at the reference's scale scores the same val as the screen's baseline",
                          same[0]["val_mean"] == res["baseline"]["val_mean"])
            if m == "regmean":
                k, r = sel["params"]["num_regmean_examples"], sel["params"]["reduce_non_diagonal_ratio"]
                for g in RW.hpo_groups(m, True):
                    tr = json.loads((RW.hpo_dir(n, m, g) / "trials.json").read_text())
                    same = [x for x in tr if x["mode"] == "baseline" and x["params"]["num_regmean_examples"] == k
                            and x["params"]["reduce_non_diagonal_ratio"] == r]
                    if same:
                        check("regmean: HPO baseline at the reference's (examples, ratio) == the screen's baseline val",
                              same[0]["val_mean"] == res["baseline"]["val_mean"])
        left = list((C.WORK / "reweight" / "wudi" / n).glob("*/*.safetensors")) if (C.WORK / "reweight" / "wudi" / n).exists() else []
        check("WUDI per-key files removed after the jobs (MB_RW_KEEP_KEYS unset)", not left, len(left))
        r = subprocess.run([sys.executable, str(MB / "pipeline.py"), "summary", "--sets", ",".join(sets)], env={**os.environ},
                           capture_output=True, text=True, cwd=str(MB))
        md = C.RUNS / f"REWEIGHT_{n}.md"
        txt = md.read_text() if md.exists() else ""
        check(f"pipeline.py summary: REWEIGHT_{n}.md with 2 methods x (4 fixed + 4 hpo) rows",
              r.returncode == 0 and txt.count("| fixed |") == 8 and txt.count("| hpo |") == 8, r.stderr[-1500:])
        print(txt, flush=True)
    del torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--runners", type=int, default=16)
    ap.add_argument("--max-hours", type=float, default=0.25)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    root = Path(a.root or tempfile.mkdtemp(prefix="toy_reweight_")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    sets = ["8", "14"]
    env = {"BACKBONE": "b32", "MB_DATA": "v1", "MB_DEVICE": "cpu", "MB_MODEL_ID": str(root / "model"),
           "MB_DATA_ROOT": str(root / "pkg"), "MB_SPLITS_DIR": str(root / "pkg" / "splits"),
           "MB_CLASSES_DIR": str(root / "pkg" / "classes"), "MB_CKPT_ROOT": str(root / "ckpts"),
           "MB_TASKSETS": str(MB / "tasksets" / "tasksets_v3_t814.json"), "MB_WORK": str(root / "work"),
           "MB_RUNS": str(root / "results"), "MB_VAL_CHUNK": "40", "MB_TEST_CHUNK": "10", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONNOUSERSITE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
           "MKL_NUM_THREADS": "2", "MB_CLAIM_STALE": "600", "MB_WUDI_SHARDS": "8", "MB_RW_SMALL_GRID": "1",
           "MB_EDGE_RULES": "none"}
    print("root", root, flush=True)
    t0 = time.time()
    if not a.verify_only:
        os.environ.update(env)
        sys.path.insert(0, str(MB))
        import config as C
        import toy_e2e as TE                                # setup helpers only (data, experts)
        if not (root / "model" / "config.json").exists():
            make_model(root)
        ts = C.task_sets()
        if not (root / "pkg").exists():
            TE.make_data(root, ts, sorted(ts["20"]))
        if not (root / "ckpts").exists():
            TE.make_experts(root, root / "model", sorted(ts["20"]))
        print(f"setup {time.time() - t0:.0f}s", flush=True)
        procs, logd = [], root / "runner_logs"
        logd.mkdir(exist_ok=True)
        for i in range(a.runners):
            e = {**os.environ, **env, "MB_RUNNER_ID": f"toyrw-{i}"}
            procs.append(subprocess.Popen(
                [sys.executable, "-W", "ignore", str(MB / "pipeline.py"), "run", "--batch", "5,6", "--sets", "8,14",
                 "--tv-tasks", "sets", "--max-hours", str(a.max_hours)], env=e, cwd=str(MB),
                stdout=open(logd / f"runner{i}.log", "a"), stderr=subprocess.STDOUT))
            time.sleep(1)
        rcs = [p.wait() for p in procs]
        print(f"runners exited {rcs} after {time.time() - t0:.0f}s", flush=True)
        check("runners exited 0 (all jobs done)", all(r == 0 for r in rcs), str(rcs))
    verify(env, sets)
    n_ok = sum(ok for _, ok in RES)
    print(f"{n_ok}/{len(RES)} checks passed in {time.time() - t0:.0f}s (root {root})", flush=True)
    sys.exit(0 if n_ok == len(RES) else 1)


if __name__ == "__main__":
    main()
