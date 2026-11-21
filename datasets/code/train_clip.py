#!/usr/bin/env python3
"""Fine-tune the CLIP vision encoder on one task with FusionBench's recipe, then evaluate (2026-09-29).

Recipe = fusion_bench/method/classification/clip_finetune.py + config/method/classification/clip_finetune.yaml
(main, identical since the first version, 2024-08):
  CLIPModel from HF; only clip_model.vision_model parameters go to the optimizer (text tower, visual_projection,
  logit_scale frozen); zero-shot head = per class, text embeddings of every template, each L2-normalised, averaged,
  re-normalised (HFCLIPClassifier.set_classification_task); logits = logit_scale.exp() * norm(image_embeds) @ head.T;
  cross-entropy; torch.optim.Adam(lr=1e-5, weight_decay=0); CosineAnnealingLR(T_max=num_steps) stepped every step;
  4000 steps; batch 128; DataLoader(shuffle=True), restarted when exhausted; seed 42; fp32 (fabric precision null);
  images: .convert("RGB") then CLIPProcessor pixel_values (no augmentation). Saved: the vision model.
  The published FusionBench model cards say "constant learning rate"; --schedule constant reproduces that variant.

Data: data/<task> (prep.py) with the strict indices of splits/<task> (split.py). Heads: classes/<task>.json (classes.py)
or, for the FusionBench 20 used to validate the pipeline, --fb-task <fusion_bench task file> in --fb-dir; the 20
FusionBench tasks retrained on our train split (val held out; 2026-09-29) use --head-json classes_fb/<task>.json.

  train_clip.py --task dtd --out ckpts/... [--schedule cosine|constant] [--train-on train|train+val]
  train_clip.py --task dtd --eval-only --vision tanganke/clip-vit-base-patch32_dtd --out results/...
"""
import argparse
import io
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parents[1]


class Split(Dataset):
    def __init__(self, task, split_names, processor, label_map=None):
        d = ROOT / "data" / task
        rep = json.loads((ROOT / "splits" / task / "report.json").read_text())
        npz = next(d.glob("*_224.npz"), None)
        self.proc, self.items = processor, []
        for sname in split_names:
            idx = np.load(ROOT / "splits" / task / f"{sname}.npy")
            src = sname if not (sname == "val" and rep["val_rows_from"] == "train") else "train"
            if npz is not None:
                z = np.load(npz)
                x, y = z[f"{src}_images"], z[f"{src}_labels"]
                y = y.reshape(len(y), -1)[:, 0]
                self.items += [(x[r], int(y[r])) for _, r in idx]
            else:
                shards = rep["shards"][src]
                tables = {}
                for s, r in idx:
                    if s not in tables:
                        t = pq.read_table(d / shards[s])
                        tables[s] = (t.column("image").to_pylist(), t.column("label").to_pylist())
                    img, lab = tables[s]
                    self.items.append((img[r], int(lab[r])))

        if label_map:                                   # raw label value -> class index (Caltech-256 uses 1..257)
            self.items = [(x, label_map[y]) for x, y in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        im = Image.fromarray(x) if isinstance(x, np.ndarray) else Image.open(io.BytesIO(x))
        im = im.convert("RGB")
        return self.proc(images=[im], return_tensors="pt")["pixel_values"][0], y


def zero_shot_head(clip, tok, classnames, templates, device):
    """HFCLIPClassifier.set_classification_task."""
    ws = []
    with torch.no_grad():
        for c in classnames:
            text = [t.format(c) for t in templates]
            inputs = tok(text, return_tensors="pt", padding=True).to(device)
            e = clip.text_model(**inputs)[1]
            e = clip.text_projection(e)
            e = e / e.norm(p=2, dim=-1, keepdim=True)
            e = e.mean(dim=0)
            ws.append(e / e.norm(p=2, dim=-1, keepdim=True))
    return torch.stack(ws, 0)


def logits_of(clip, head, pixel_values):
    img = clip.visual_projection(clip.vision_model(pixel_values=pixel_values)[1])
    img = img / img.norm(p=2, dim=-1, keepdim=True)
    return clip.logit_scale.exp() * img @ head.t()


@torch.no_grad()
def evaluate(clip, head, ds, device, workers, bs=256):
    clip.eval()
    correct = n = 0
    for x, y in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        p = logits_of(clip, head, x.to(device)).argmax(-1).cpu()
        correct += int((p == y).sum())
        n += len(y)
    clip.train()
    return correct / max(n, 1)


def load_head_spec(args):
    if args.head_json:                                   # e.g. classes_fb/<task>.json, exported from FusionBench's registry
        return json.loads(Path(args.head_json).read_text())
    if args.fb_task:
        import ast
        src = (Path(args.fb_dir) / f"{args.fb_task}.py").read_text()
        out = {}
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "classnames":
                    out["classnames"] = ast.literal_eval(node.value)
                elif node.targets[0].id == "templates":
                    out["templates"] = [ast.unparse(e.body)[1:].strip("'\"").replace("{c}", "{}") for e in node.value.elts]
        return out
    return json.loads((ROOT / "classes" / f"{args.task}.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--train-on", choices=["train", "train+val"], default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="split each batch into this many micro-batches (same gradient; for ViT-L/14 at batch 128)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--vision", default=None, help="eval-only: a CLIPVisionModel repo/path to evaluate")
    ap.add_argument("--fb-task", default=None)
    ap.add_argument("--head-json", default=None, help="class names / templates file (overrides classes/<task>.json)")
    ap.add_argument("--fb-dir", default=str(ROOT / "code" / "fusionbench_tasks"))
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer, CLIPVisionModel
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    clip = CLIPModel.from_pretrained(args.model).to(device)
    proc, tok = CLIPProcessor.from_pretrained(args.model), CLIPTokenizer.from_pretrained(args.model)
    spec = load_head_spec(args)
    head = zero_shot_head(clip, tok, spec["classnames"], spec["templates"], device)
    lm = {v: i for i, v in enumerate(spec["label_values"])} if "label_values" in spec else None
    val, test = Split(args.task, ["val"], proc, lm), Split(args.task, ["test"], proc, lm)
    res = {"task": args.task, "model": args.model, "n_classes": len(spec["classnames"]), "templates": spec["templates"],
           "counts": {"val": len(val), "test": len(test)}}
    if args.eval_only:
        if args.vision:
            clip.vision_model.load_state_dict(CLIPVisionModel.from_pretrained(args.vision).vision_model.state_dict())
            res["vision"] = args.vision
        res.update(val_acc=evaluate(clip, head, val, device, workers), test_acc=evaluate(clip, head, test, device, workers))
        (out / "eval.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return
    train = Split(args.task, ["train"] + (["val"] if args.train_on == "train+val" else []), proc, lm)
    res["counts"]["train"] = len(train)
    res["zero_shot"] = {"val": evaluate(clip, head, val, device, workers), "test": evaluate(clip, head, test, device, workers)}
    print("zero-shot", res["zero_shot"], flush=True)
    for p in clip.parameters():
        p.requires_grad_(False)
    for p in clip.vision_model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam([p for p in clip.vision_model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps) if args.schedule == "cosine" else None
    g = torch.Generator(); g.manual_seed(args.seed)
    loader = DataLoader(train, batch_size=args.bs, shuffle=True, num_workers=workers, generator=g, drop_last=False,
                        persistent_workers=True)
    it, losses, t0 = iter(loader), [], time.time()
    clip.train()
    for step in range(args.steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        opt.zero_grad()
        if args.grad_accum == 1:
            loss = F.cross_entropy(logits_of(clip, head, x.to(device)), y.to(device))
            loss.backward()
        else:   # same gradient as the whole batch (mean CE; CLIP's vision tower has no batch-dependent layers)
            loss = 0.0
            for xc, yc in zip(x.chunk(args.grad_accum), y.chunk(args.grad_accum)):
                lc = F.cross_entropy(logits_of(clip, head, xc.to(device)), yc.to(device)) * (len(yc) / len(y))
                lc.backward()
                loss = loss + lc.detach()
        opt.step()
        if sched:
            sched.step()
        if step % 50 == 0 or step == args.steps - 1:
            losses.append((step, round(loss.item(), 5)))
            print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    res["train_seconds"] = round(time.time() - t0)
    res["final"] = {"val": evaluate(clip, head, val, device, workers), "test": evaluate(clip, head, test, device, workers)}
    res["recipe"] = {"optimizer": "Adam", "lr": args.lr, "weight_decay": 0, "schedule": args.schedule, "steps": args.steps,
                     "batch_size": args.bs, "seed": args.seed, "precision": "fp32", "train_on": args.train_on,
                     "grad_accum": args.grad_accum}
    res["loss"] = losses
    vm = CLIPVisionModel.from_pretrained(args.model)
    vm.vision_model.load_state_dict(clip.vision_model.state_dict())
    vm.save_pretrained(out / "vision_model")
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print("final", res["final"], flush=True)


if __name__ == "__main__":
    main()
