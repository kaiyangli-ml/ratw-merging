#!/usr/bin/env python3
"""Evaluate merged models with FusionBench taskpool semantics (common.FBEvaluator, precision stage "fb": fp32 pixels,
fp32 model, matmul TF32 off, cuDNN TF32 at the torch default, batch 128) -- the evaluator of fb/sweep.py's val grid,
finalize test and FusionBench default rows. (The 2026-09-30 version is in results/legacy_val256_2026-09-30/code/.)

The evaluated model is merge_job.model_state(theta_0, artifact, kind, lambda) = theta_0 + lambda * tau (kind tau) or
theta (kind theta) loaded into a pretrained CLIPVisionModel of the backbone; theta_0 for pretrained.

  val  : {"split": "val", "n", "method", "mdir", "tag", "points": [{"params", "lambda", "src"}, ...]}
         -> RUNS/<n>/tuned_<method>/points/<pid>.json = the sweep.py trial record {"params", "val_avg",
            "val_per_task" (FusionBench task names, 0..1), "seconds"} + {"src", "merge", "gpu", "host", "precision"};
            existing point files are skipped (resume after preemption)
  test : {"split": "test", "n", "name", "tasks", "chunk", and either "selected": true (artifact from
         runs/<n>/<name>/selected.json) or "mdir", "tag", "lambda", "params" (mdir null = the pretrained model)}
         -> RUNS/<n>/<name>/test/c<chunk>.json {"report": {task: {accuracy, loss}}, "tasks", "merge", ...}
         (aggregate.py report assembles the chunks into report.json)
Usage: eval_job.py '<json>'
RUNS = config.RUNS (MB_RUNS, default WORK/runs).
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
from baselines_jobs import pid, runs_dir, tuned_dir  # noqa: E402
from merge_job import load_merged, model_state  # noqa: E402


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def main(job):
    from common import FBEvaluator, TVStore, device_name, precision, precision_state, task_sets, vision_model
    n = str(job["n"])
    dev = C.DEVICE
    theta0 = TVStore().theta0()
    gpu = device_name(0)
    if job["split"] == "val":
        out_dir = tuned_dir(n, job["method"]) / "points"
        todo = [p for p in job["points"] if not (out_dir / f"{pid(p['params'])}.json").exists()]
        if not todo:
            print("all points done", flush=True)
            return
        tasks = task_sets()[n]
        tensors, kind, _ = load_merged(n, job["mdir"], job["tag"])
        with precision("fb"):
            model, ev = vision_model(dev), FBEvaluator(dev)
            for p in todo:
                t0 = time.time()
                lam = p["lambda"]
                model.load_state_dict(C.to_hf_keys(model_state(theta0, tensors, kind, lam)))
                rep = ev.evaluate(model, tasks, "val", fb_keys=True)
                r = {"params": p["params"], "val_avg": rep["average"]["accuracy"],
                     "val_per_task": {t: v["accuracy"] for t, v in rep.items() if t != "average"},
                     "seconds": round(time.time() - t0), "src": p["src"],
                     "merge": {"mdir": job["mdir"], "tag": job["tag"], "lambda": lam, "kind": kind},
                     "gpu": gpu, "host": socket.gethostname(), "precision": precision_state()}
                _write(out_dir / f"{pid(p['params'])}.json", r)
                print(f"val {n} {job['method']} {p['params']} {r['val_avg']:.4f} ({r['seconds']}s)", flush=True)
        return
    # test chunk
    name = job["name"]
    out = runs_dir(n) / name / "test" / f"c{job['chunk']}.json"
    if job.get("selected"):
        sel = json.loads((runs_dir(n) / name / "selected.json").read_text())
        mdir, tag, lam, params = sel["merge"]["mdir"], sel["merge"]["tag"], sel["merge"]["lambda"], sel["params"]
    else:
        mdir, tag, lam, params = job["mdir"], job["tag"], job["lambda"], job["params"]
    if out.exists():
        old = json.loads(out.read_text())
        if old["merge"]["mdir"] == mdir and old["merge"]["tag"] == tag and old["merge"]["lambda"] == lam:
            print("exists", out, flush=True)
            return
    if mdir is None:
        state, kind = theta0, "theta"
    else:
        tensors, kind, _ = load_merged(n, mdir, tag)
        state = model_state(theta0, tensors, kind, lam)
    t0 = time.time()
    with precision("fb"):
        model = vision_model(dev)
        model.load_state_dict(C.to_hf_keys(state))
        rep = FBEvaluator(dev).evaluate(model, job["tasks"], "test", fb_keys=True)
    rep.pop("average")
    _write(out, {"name": name, "chunk": job["chunk"], "tasks": job["tasks"], "params": params, "report": rep,
                 "merge": {"mdir": mdir, "tag": tag, "lambda": lam, "kind": kind}, "seconds": round(time.time() - t0),
                 "gpu": gpu, "host": socket.gethostname(), "precision": precision_state()})
    print(f"test {n} {name} chunk {job['chunk']}: {[round(v['accuracy'], 4) for v in rep.values()]} "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
