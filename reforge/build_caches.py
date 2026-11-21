#!/usr/bin/env python3
"""Zero-shot heads (WORK/heads.pt) and the fixed val subsets (WORK/valcache/<task>.pt) of the profile's tasks.

Protocol (config.py, MB_PROTOCOL=ours): <= 1000 val images per task with Ds100Split's rule, decoded with FusionBench's
ImageClassificationDataset semantics and the backbone's CLIPProcessor, stored as fp32 (the exact processor output;
ValCache's fp16 is derived with .half()). Per task the file holds pixels, labels, the subset positions into
splits/<task>/val.npy, the selected val.npy rows, n_val and the rule. Also written:
  valcache/positions.json  {task: {"n_val", "positions"}}  (the record of which val images are used)
  valcache/manifest.json   config snapshot; per task n, n_val, sha256 of the fp32 pixel bytes and of the labels
  valcache/check.json      pretrained model on every val subset: FBEvaluator (stage fb, accuracy 0..1) and
                           ValCache (stage valcache, percent)
  valcache/READY           once all 100 tasks are cached
Resumable: tasks whose file exists (and matches the protocol) are skipped.

Usage: build_caches.py [--tasks 20|50|100|t1,t2,...] [--workers 8] [--no-check]
MB_PROTOCOL=legacy_val256: the repo's 2026-09-30 behaviour (<= 256 images by permutation, legacy heads), unchanged.
"""
import argparse
import hashlib
import json
import time

import torch

import config as C
from common import (WORK, FBEvaluator, ValCache, build_val_task, clip_parts, data_name, heads, load_val, precision,
                    processor, task_sets, val_cache_path, vision_model)


def legacy_main():
    from common import all_tasks, eval_val, val_cache
    hd = heads()
    for i, t in enumerate(all_tasks()):
        x, y, idx = val_cache(t)
        print(f"{i + 1}/100 {t} {tuple(x.shape)}", flush=True)
    clip = clip_parts("cuda")[0]
    acc = eval_val(clip, all_tasks(), hd)
    (WORK / "valcache" / "check.json").write_text(json.dumps({"zero_shot_val_subset": acc}, indent=1))
    (WORK / "valcache" / "READY").write_text("ok\n")
    print("CACHES_READY mean zero-shot on val subsets", sum(acc.values()) / len(acc))


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main(tasks, workers=8, check=True):
    print(json.dumps(C.describe()), flush=True)
    (WORK / "valcache").mkdir(parents=True, exist_ok=True)
    hd = heads(C.DEVICE, tasks)
    proc = processor()
    man_f, pos_f = WORK / "valcache" / "manifest.json", WORK / "valcache" / "positions.json"
    man = json.loads(man_f.read_text()) if man_f.exists() else {"config": C.describe(), "tasks": {}}
    pos = json.loads(pos_f.read_text()) if pos_f.exists() else {}
    for i, t in enumerate(tasks):
        f = val_cache_path(t)
        if f.exists() and t in man["tasks"] and t in pos:
            load_val(t, memo=False)                       # asserts the protocol of the existing file
            print(f"{i + 1}/{len(tasks)} {t} exists", flush=True)
            continue
        t0 = time.time()
        blob = build_val_task(t, proc, workers=workers)
        tmp = f.with_suffix(".pt.part")
        torch.save(blob, tmp)
        tmp.rename(f)
        man["tasks"][t] = {"n": len(blob["labels"]), "n_val": blob["n_val"], "shape": list(blob["pixels"].shape),
                           "pixels_fp32_sha256": sha(blob["pixels"]), "labels_sha256": sha(blob["labels"])}
        pos[t] = {"n_val": blob["n_val"], "positions": blob["positions"].tolist()}
        man_f.write_text(json.dumps(man, indent=1))
        pos_f.write_text(json.dumps(pos))
        print(f"{i + 1}/{len(tasks)} {t} {tuple(blob['pixels'].shape)} of n_val={blob['n_val']} ({time.time() - t0:.0f}s)",
              flush=True)
        del blob
    if check:
        model = vision_model(C.DEVICE)
        with precision("fb"):
            rep = FBEvaluator(C.DEVICE, hd=hd).evaluate(model, tasks, "val", fb_keys=False)
        clip = clip_parts(C.DEVICE)[0]
        with precision("valcache"):
            vc = ValCache(tasks, C.DEVICE0)
            mean, accs = vc.score(model.vision_model, clip.visual_projection, hd)
        (WORK / "valcache" / "check.json").write_text(json.dumps(
            {"model": C.MODEL_ID, "tasks": tasks, "fb_evaluator_val": rep, "valcache_val_mean": mean,
             "valcache_val_accs": accs}, indent=1))
        print(f"pretrained val: FBEvaluator {rep['average']['accuracy']:.4f}, ValCache {mean:.2f}", flush=True)
    if set(task_sets()["100"]) <= set(man["tasks"]):
        (WORK / "valcache" / "READY").write_text("ok\n")
    print("CACHES_DONE", len(man["tasks"]), "tasks cached", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="100", help="a set name (20 / 50 / 100) or a comma-separated task list")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    if C.LEGACY:
        legacy_main()
    else:
        ts = task_sets()
        main(ts[a.tasks] if a.tasks in ts else [data_name(t) for t in a.tasks.split(",")], a.workers, not a.no_check)
