#!/usr/bin/env python3
"""Fisher weights of one task's fine-tuned expert, with nested snapshots (porting plan P2, new).

Numerics = FusionBench 0.2.33 FisherMergingForCLIPVisionModel.get_fisher_weights (fusion_bench_config/method/
fisher_merging/clip_fisher_merging.yaml: batch_size 32, num_workers 0, no shuffle, exclude_param_names_regex []):
  * images: the task's train split (Ds100Split(task, "train") = common.Split) in split order, NOT shuffled, batches of
    32; the loop stops before the first batch at which >= num_fisher_examples images were used -> positions
    0 .. ceil(k / 32) * 32 - 1 (all of them when the split is smaller); so a snapshot after that batch equals a separate
    run with num_fisher_examples = k (nested sizes from one pass);
  * logits: CLIPClassificationMixin.compute_logits with the zero-shot head built by setup_zero_shot_classification_head
    ON THE CPU (FusionBench loads the pretrained CLIPModel on the CPU and runs HFCLIPClassifier.set_classification_task
    there), visual_projection and logit_scale.exp() of the pretrained CLIPModel, moved to the GPU;
  * per batch: p = softmax(logits).detach(), s = sum(sqrt(p) * log_softmax(logits)), model.zero_grad(),
    s.backward(), F_batch = grad ** 2 for every parameter of model.state_dict(keep_vars=True), moved to the CPU;
  * F = first batch's F, += every later batch (CPU, fp32, batch order), then /= number of images used.
Precision stage "fb" (fp32, matmul TF32 off, cuDNN TF32 on = the torch defaults of the B/32 runs).
Output: WORK/fisher/n<k>/<task>.safetensors (store keys, every vision parameter) + <task>.json (positions used).
Merging (merge_job.py fisher_merging) = fusion_bench merging_with_fisher_weights on these, key by key.
Usage: fisher_job.py <task> [--sizes 256,512,1024] [--workers 8]
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader

import config as C
from common import WORK, Processed, classnames_and_templates, data_name, precision, processor
from grams_job import BATCH, TrainSubset, n_train, snapshot_points


def cpu_head(task):
    """(zero-shot head [C, D] fp32 CPU, visual_projection (frozen copy, CPU), logit_scale.exp() CPU) exactly as
    FusionBench's CLIPClassificationMixin.setup_zero_shot_classification_head builds them (pretrained CLIPModel on CPU)."""
    from fusion_bench.models.hf_clip import HFCLIPClassifier
    from transformers import CLIPModel
    clip = CLIPModel.from_pretrained(C.MODEL_ID)
    clf = HFCLIPClassifier(clip, processor())
    proj = copy.deepcopy(clip.visual_projection)
    proj.requires_grad_(False)
    lse = clip.logit_scale.data.clone().exp()
    with torch.no_grad():
        clf.set_classification_task(*classnames_and_templates(task))
    return clf.zeroshot_weights.detach().clone(), proj, lse


def fisher_nested(model, batches, head, proj, lse, sizes, n_avail):
    """FusionBench's get_fisher_weights loop with snapshots: -> {k: {param name: F}} (model.state_dict names).
    batches: iterable of pixel tensors on the model's device in sample order; head / proj / lse on that device."""
    names = list(model.state_dict().keys())                         # get_param_names_to_merge(..., []) = all
    stops = snapshot_points(sizes, n_avail)
    acc, computed, out = None, 0, {}
    for x in batches:
        if computed >= max(stops.values()):
            break
        image_embeds = model(x)[1]
        image_embeds = proj(image_embeds)
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        logits_per_text = torch.matmul(head, image_embeds.t()) * lse
        logits = logits_per_text.t()
        labels_probabilities = torch.softmax(logits, dim=-1).detach()
        labels_log_probabilities = torch.log_softmax(logits, dim=-1)
        labels_expectations = torch.sqrt(labels_probabilities) * labels_log_probabilities
        sum_labels_expectations = labels_expectations.sum(dim=-1).sum(dim=0)
        model.zero_grad()
        sum_labels_expectations.backward()
        bw = {n: v.grad.detach() ** 2 for n, v in model.state_dict(keep_vars=True).items() if n in names}
        bw = {n: v.detach().cpu() for n, v in bw.items()}
        if acc is None:
            acc = bw
        else:
            for n in acc:
                acc[n] += bw[n]
        computed += x.size(0)
        for k, s in stops.items():
            if s == computed:
                snap = {}
                for n, v in acc.items():
                    c = v.clone()
                    c /= computed
                    snap[n] = c
                out[k] = snap
    assert set(out) == set(sizes), (sorted(out), sizes, computed)
    return out


def out_paths(task, k):
    d = WORK / "fisher" / f"n{k}"
    return d / f"{data_name(task)}.safetensors", d / f"{data_name(task)}.json"


def main(task, sizes, workers=8, device=None):
    device = C.DEVICE if device is None else device
    from transformers import CLIPVisionModel
    task = data_name(task)
    todo = [k for k in sizes if not all(p.exists() for p in out_paths(task, k))]
    if not todo:
        print("FISHER_EXIST", task, sizes, flush=True)
        return
    t0 = time.time()
    n = n_train(task)
    stops = snapshot_points(sizes, n)
    pos = np.arange(max(stops.values()), dtype=np.int64)
    sub = TrainSubset(task, pos)
    loader = DataLoader(Processed(sub, processor()), batch_size=BATCH, shuffle=False, num_workers=workers)
    head, proj, lse = cpu_head(task)
    with precision("fb"):
        model = CLIPVisionModel.from_pretrained(C.ckpt_dir(task)).to(device)
        F = fisher_nested(model, (x.to(device) for x, _ in loader), head.to(device), proj.to(device), lse.to(device),
                          sizes, n)
    for k in todo:                                   # existing sizes are never rewritten (merges may have used them)
        f, j = out_paths(task, k)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        save_file({kk: v.contiguous() for kk, v in C.to_store_keys(F[k]).items()},
                  str(tmp), metadata={"num_examples": str(k), "n_used": str(stops[k])})
        os.replace(tmp, f)
        j.write_text(json.dumps({"task": task, "num_fisher_examples": k, "n_used": int(stops[k]), "n_train": int(n),
                                 "positions": pos[:stops[k]].tolist(), "rule": "train split order (no shuffle)",
                                 "batch": BATCH, "ckpt": str(C.ckpt_dir(task)), "model_id": C.MODEL_ID,
                                 "backbone": C.BACKBONE, "precision": "fb", "head": "cpu (FusionBench mixin)"}))
    print(f"FISHER_DONE {task} sizes {sizes} used {[stops[k] for k in sizes]} of n_train={n} ({time.time() - t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sizes", default="256,512,1024")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    main(a.task, sorted(int(x) for x in a.sizes.split(",")), a.workers)
