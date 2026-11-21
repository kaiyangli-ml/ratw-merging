#!/usr/bin/env python3
"""RegMean Gram matrices of one task's fine-tuned expert, with nested snapshots (porting plan P2; replaces
regmean_grams.py, kept in results/legacy_val256_2026-09-30/code/).

Numerics = FusionBench 0.2.33 RegMeanAlgorithmForCLIP.get_regmean_weights: forward hooks on the nn.Linear modules of
the fine-tuned CLIPVisionModel (fp32, no_grad, precision stage "fb" = the torch defaults of the B/32 runs), per batch of
32 images  x = input.reshape(-1, d) over all tokens,  xtx = x^T x,  first batch G = xtx / m, then
G = (G * cnt + xtx) / (cnt + m)  (cnt, m = token rows). FusionBench stops before the first batch at which >= k images
were seen, so with batches of 32 a size k uses exactly ceil(k / 32) batches; a snapshot after that batch is the Gram
matrix of a separate run with num_regmean_examples = k on the same image order (nested sizes from one pass).

Image sample (user decision, Q5 (a)): FusionBench draws a shuffled loader (unseeded in the B/32 sweeps); here the images
are the first k positions of the fixed permutation np.random.default_rng(0).permutation(n_train) of the task's
splits/<task>/train.npy rows (all of them when n_train < k), in that order. The used positions are recorded, so the
ReForge-DA sample of the RegMean anchor's chain can exclude them (reforge_pp.py reads grams/n<k>/<task>.json).
q_proj / k_proj / v_proj see the same input, so their Gram is stored once as <layer>.self_attn.qkv_in.

Output: WORK/grams/n<k>/<task>.safetensors (store keys: encoder.layers.N.self_attn.{qkv_in,out_proj}, .mlp.{fc1,fc2})
and WORK/grams/n<k>/<task>.json {"positions", "rows", "n_train", "n_used", "rule", "batch", ...}.
Usage: grams_job.py <task> [--sizes 128,256,512,1024] [--workers 8]

TrainSubset (also used by fisher_job.py and extra_baselines.py LOT): the items of common.Split(task, "train") at given
positions without decoding / copying the whole split (tests/test_baselines_cpu.py checks equality with Split).
"""
import argparse
import io
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader

import config as C
from common import DATA_DIR, SPLITS_DIR, WORK, Processed, class_json, data_name, precision, processor

BATCH = 32                    # FusionBench clip_regmean.yaml / clip_fisher_merging.yaml dataloader_kwargs.batch_size
GRAM_RULE = "np.random.default_rng(0).permutation(n_train)[:k]"


def read_rows(path, rows, columns=("image", "label")):
    """Values of `columns` at the sorted file rows `rows` of one parquet file: (list per column), the same Python values
    as pq.read_table(path).column(c).to_pylist()[r]. Reads only the row groups that hold a requested row and takes per
    chunk: ChunkedArray.take over the whole file concatenates the chunks first, which overflows the int32 offsets of a
    binary column above 2 GiB (sun397's 7.3 GB train shard: "ArrowInvalid: offset overflow while concatenating arrays",
    T2 2026-10-01)."""
    pf = pq.ParquetFile(path)
    md = pf.metadata
    starts = np.cumsum([0] + [md.row_group(g).num_rows for g in range(md.num_row_groups)])
    rows = np.asarray(rows, dtype=np.int64)
    assert len(rows) == 0 or (np.all(np.diff(rows) > 0) and rows[0] >= 0 and rows[-1] < starts[-1]), path
    groups = np.searchsorted(starts, rows, side="right") - 1
    out = [[] for _ in columns]
    for g in np.unique(groups):
        local = rows[groups == g] - starts[g]
        t = pf.read_row_group(int(g), columns=list(columns))
        for j, c in enumerate(columns):
            col = t.column(c)
            cst = np.cumsum([0] + [len(ch) for ch in col.chunks])
            cix = np.searchsorted(cst, local, side="right") - 1
            for ci in np.unique(cix):
                out[j] += col.chunk(int(ci)).take(local[cix == ci] - cst[ci]).to_pylist()
        del t
    return out


class TrainSubset:
    """Rows `positions` (into splits/<task>/train.npy, in the given order) of a task's train split; image(i) is
    common.Split(task, "train").image(positions[i]) (same decoding, label map and RGB conversion)."""

    def __init__(self, task, positions):
        name = data_name(task)
        self.task = name
        d, s = DATA_DIR / name, SPLITS_DIR / name
        rep = json.loads((s / "report.json").read_text())
        idx = np.load(s / "train.npy")
        self.n_split = len(idx)
        self.positions = np.asarray(positions, dtype=np.int64)
        assert len(self.positions) == 0 or (self.positions.min() >= 0 and self.positions.max() < len(idx)), name
        self.rows = idx[self.positions]
        cj = class_json(name)
        lv = cj.get("label_values") if cj else None
        lmap = {v: i for i, v in enumerate(lv)} if lv else None
        npz = next(d.glob("*_224.npz"), None)
        if npz is not None:
            z = np.load(npz)
            x, y = z["train_images"], z["train_labels"]
            y = y.reshape(len(y), -1)[:, 0]
            self.items = [(np.array(x[r]), int(y[r])) for _, r in self.rows]
            del x, y, z
        else:
            shards = rep["shards"]["train"]
            need = {}
            for sh, r in self.rows:
                need.setdefault(int(sh), set()).add(int(r))
            got = {}
            for sh, rs in need.items():
                rs = sorted(rs)
                ims, lbs = read_rows(d / shards[sh], rs)
                for r, im, lb in zip(rs, ims, lbs):
                    got[(sh, r)] = (im, int(lb))
            self.items = [got[(int(sh), int(r))] for sh, r in self.rows]
        if lmap:
            self.items = [(x, lmap[y]) for x, y in self.items]

    def __len__(self):
        return len(self.items)

    def image(self, i):
        x, y = self.items[i]
        im = Image.fromarray(x) if isinstance(x, np.ndarray) else Image.open(io.BytesIO(x))
        return im.convert("RGB"), y


def n_train(task):
    return len(np.load(SPLITS_DIR / data_name(task) / "train.npy", mmap_mode="r"))


def gram_positions(n, k):
    return np.random.default_rng(0).permutation(n)[:min(k, n)].astype(np.int64)


def snapshot_points(sizes, n_avail, bs=BATCH):
    """{k: number of images seen when FusionBench stops for num_examples = k} (whole batches; all if fewer)."""
    return {k: min(n_avail, -(-k // bs) * bs) for k in sizes}


def module_key(name):
    """CLIPVisionModel module name -> stored Gram key (store convention; q/k/v share qkv_in) or None."""
    if not name.startswith(C.HF_PREFIX):
        return None
    name = name[len(C.HF_PREFIX):]
    if name.endswith((".k_proj", ".v_proj")):
        return None
    return name.replace(".q_proj", ".qkv_in")


class GramAccumulator:
    """FusionBench's regmean hook state for a set of modules (running mean of x^T x over all token rows)."""

    def __init__(self):
        self.G, self.cnt, self.n_act = {}, {}, {}

    def hook(self, name):
        def f(module, inp, out):
            x = inp[0].detach()
            b = x.shape[0]
            x = x.reshape(-1, x.shape[-1])
            xtx = torch.matmul(x.transpose(0, 1), x)
            if name not in self.G:
                self.G[name] = xtx / x.shape[0]
                self.cnt[name] = x.shape[0]
                self.n_act[name] = b
            else:
                self.G[name] = (self.G[name] * self.cnt[name] + xtx) / (self.cnt[name] + x.shape[0])
                self.cnt[name] += x.shape[0]
                self.n_act[name] += b
        return f

    def snapshot(self):
        return {k: v.detach().cpu().clone() for k, v in self.G.items()}


@torch.no_grad()
def grams_nested(model, batches, sizes, n_avail):
    """Run `batches` (iterable of pixel tensors on the model's device, BATCH images each, in sample order) through
    `model` (a CLIPVisionModel) with Gram hooks; -> {k: {key: G}} for every k in sizes."""
    acc = GramAccumulator()
    hs = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            key = module_key(name)
            if key is not None:
                hs.append(m.register_forward_hook(acc.hook(key)))
    stops = snapshot_points(sizes, n_avail)
    out, seen = {}, 0
    for x in batches:
        if seen >= max(stops.values()):
            break
        model(pixel_values=x)                     # FusionBench: compute_logits -> module(images); hooks see the same
        seen += x.shape[0]
        for k, s in stops.items():
            if s == seen:
                out[k] = acc.snapshot()
    for h in hs:
        h.remove()
    assert set(out) == set(sizes), (sorted(out), sizes, seen)
    return out


def out_paths(task, k):
    d = WORK / "grams" / f"n{k}"
    return d / f"{data_name(task)}.safetensors", d / f"{data_name(task)}.json"


def main(task, sizes, workers=8, device=None):
    from transformers import CLIPVisionModel
    device = C.DEVICE if device is None else device
    task = data_name(task)
    todo = [k for k in sizes if not all(p.exists() for p in out_paths(task, k))]
    if not todo:
        print("GRAMS_EXIST", task, sizes, flush=True)
        return
    t0 = time.time()
    n = n_train(task)
    pos = gram_positions(n, max(sizes))
    stops = snapshot_points(sizes, len(pos))
    sub = TrainSubset(task, pos[:max(stops.values())])
    loader = DataLoader(Processed(sub, processor()), batch_size=BATCH, shuffle=False, num_workers=workers)
    with precision("fb"):
        model = CLIPVisionModel.from_pretrained(C.ckpt_dir(task)).to(device)
        G = grams_nested(model, (x.to(device) for x, _ in loader), sizes, len(pos))
    for k in todo:                                   # existing sizes are never rewritten (merges may have used them)
        f, j = out_paths(task, k)
        f.parent.mkdir(parents=True, exist_ok=True)
        used = pos[:stops[k]]
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        save_file({kk: v.contiguous() for kk, v in G[k].items()}, str(tmp),
                  metadata={"num_examples": str(k), "n_used": str(len(used))})
        os.replace(tmp, f)
        j.write_text(json.dumps({"task": task, "num_regmean_examples": k, "n_used": int(len(used)), "n_train": int(n),
                                 "positions": used.tolist(), "rows": sub.rows[:len(used)].tolist(), "rule": GRAM_RULE,
                                 "batch": BATCH, "ckpt": str(C.ckpt_dir(task)), "model_id": C.MODEL_ID,
                                 "backbone": C.BACKBONE, "precision": "fb"}))
    print(f"GRAMS_DONE {task} sizes {sizes} used {[stops[k] for k in sizes]} of n_train={n} ({time.time() - t0:.0f}s)",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sizes", default="128,256,512,1024")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    a = ap.parse_args()
    main(a.task, sorted(int(x) for x in a.sizes.split(",")), a.workers)
