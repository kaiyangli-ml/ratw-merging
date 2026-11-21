#!/usr/bin/env python3
"""Task-vector store, filled incrementally: for every vision-encoder parameter key, a float32 memmap of shape
(n_tasks, *shape) holding tau_t = theta_t - theta_0 in task order, plus theta_0 (tv/pretrained.pt).
tv/manifest.json lists the tasks whose rows are filled ("filled"); a set can be merged once all of its tasks are filled.

Backbone, checkpoint root and task order come from config.py (BACKBONE, MB_DATA, MB_CKPT_ROOT, MB_TASKSETS):
  l14 v3: <pkg>/ckpts/clip-vit-large-patch14/<task>
  b32 v1: dataset100/ckpts/clip-vit-base-patch32/<task> (the "clean" experts of the B/32 runs_clean results)
Rows follow config.all_tasks() (the 100-set order) unless --tasks gives another list (tests). Keys are
CLIPVisionTransformer keys (encoder.layers.N....), theta_0 = CLIPVisionModel.from_pretrained(model id), float32;
tau = ckpt.float() - theta_0 (the same fp32 subtraction as reforge_fb.collect). A checkpoint counts as present when
<task>/vision_model/model.safetensors and <task>/result.json exist. Loops until every checkpoint has arrived unless
--once.
Usage: build_tv_store.py [--tasks t1,t2,...] [--out DIR] [--once]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPVisionModel

import config as C
from common import WORK, all_tasks, data_name, pretrained_vision_sd


def main(tasks, out, once=False):
    out.mkdir(parents=True, exist_ok=True)
    man_f = out / "manifest.json"
    if (out / "pretrained.pt").exists() and man_f.exists():
        theta0 = torch.load(out / "pretrained.pt")
        man = json.loads(man_f.read_text())
        assert man["tasks"] == tasks and man.get("model_id", C.MODEL_ID) == C.MODEL_ID, "store built for other tasks / model"
        filled = man["filled"]
    else:
        theta0, filled = pretrained_vision_sd("store"), []
        torch.save(theta0, out / "pretrained.pt")
    keys = list(theta0)
    assert sum(k.startswith("encoder.layers.") and k.endswith("self_attn.q_proj.weight") for k in keys) == C.NUM_LAYERS
    mode = lambda k: "r+" if (out / f"{k}.npy").exists() else "w+"
    mm = {k: np.lib.format.open_memmap(out / f"{k}.npy", mode=mode(k), dtype=np.float32, shape=(len(tasks), *theta0[k].shape))
          for k in keys}

    def write_manifest():
        man_f.write_text(json.dumps({"tasks": tasks, "keys": keys, "shapes": {k: list(theta0[k].shape) for k in keys},
                                     "filled": filled, "model_id": C.MODEL_ID, "backbone": C.BACKBONE,
                                     "ckpt_root": str(C.CKPT_ROOT)}, indent=1))

    write_manifest()
    while len(filled) < len(tasks):
        new = [t for t in tasks if t not in filled and (C.ckpt_dir(t) / "model.safetensors").exists()
               and (C.ckpt_dir(t).parent / "result.json").exists()]
        for t in new:
            i = tasks.index(t)
            sd = CLIPVisionModel.from_pretrained(C.ckpt_dir(t)).vision_model.state_dict()
            assert set(sd) == set(keys), t
            for k in keys:
                mm[k][i] = (sd[k].float() - theta0[k]).numpy()
                mm[k].flush()
            filled.append(t)
            write_manifest()
            print(f"filled {len(filled)}/{len(tasks)} {t}", flush=True)
        if len(filled) < len(tasks):
            if once:
                print("missing checkpoints:", [t for t in tasks if t not in filled], flush=True)
                break
            time.sleep(60)
    print("TV_STORE_DONE" if len(filled) == len(tasks) else "TV_STORE_PARTIAL", len(filled), "tasks", len(keys), "keys",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None, help="comma-separated task list (default: the 100-set, in its order)")
    ap.add_argument("--out", default=None, help="store directory (default WORK/tv)")
    ap.add_argument("--once", action="store_true", help="do not wait for missing checkpoints")
    a = ap.parse_args()
    main([data_name(t) for t in a.tasks.split(",")] if a.tasks else all_tasks(), Path(a.out) if a.out else WORK / "tv", a.once)
