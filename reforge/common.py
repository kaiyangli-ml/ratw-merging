"""Shared pieces of the merging benchmark: data, val subsets, heads, the two evaluators, the task-vector store.

Port of the original ViT-B/32 scheme (dataset100/fb), 2026-10-01. Backbone, roots and task sets
come from config.py. The protocol is the B/32 one:

  * Val subset (config.VAL_CAP = 1000): exactly ds100_fb.Ds100Split(task, "val", max_items=1000, seed=0), i.e. the
    positions np.sort(np.random.default_rng(0).choice(n, 1000, replace=False)) into splits/<task>/val.npy when n > 1000,
    else all n rows. The positions are saved with every val cache (build_caches.py).
  * Images: Ds100Split items -> FusionBench ImageClassificationDataset (PIL .convert("RGB"), CLIPProcessor
    pixel_values of one image). Cached once as fp32 (the exact processor output); fp16 = fp32.half() (as ValCache).
  * Heads: FusionBench's own HFCLIPClassifier.set_classification_task with FusionBench's class names / templates for
    its 20 tasks and classes/<task>.json for the others (what ds100_fb registers), pretrained CLIPModel, TF32 off.
  * Two evaluators, as in B/32:
      FBEvaluator  - FusionBench CLIPVisionModelTaskPool semantics (grids, finalize, default rows, pretrained, test of
                     every method): fp32 pixels, fp32 model, HFCLIPClassifier logits, torchmetrics accuracy, batch 128,
                     precision stage "fb" (matmul TF32 off, cuDNN TF32 on = torch defaults).
      ValCache     - reforge_fb.ValCache (ReForge BO objective, anchor val, measure): fp16 pixels, bf16 autocast,
                     batch 1024, precision stage "valcache" (both TF32 flags off); accuracies in percent.
  * No global TF32 setting: every entry point calls set_precision(<stage>) (config.PRECISION).

MB_PROTOCOL=legacy_val256 keeps the repo's 2026-09-30 L/14 behaviour (<= 256 val images by permutation, global TF32,
train_clip heads, fp32 batch-256 evaluator, repo 50-set) behind the old function names (val_cache, eval_val,
eval_split, set_vision, settings, heads), so the legacy scripts and results (results/legacy_val256_2026-09-30/) stay
reproducible. val_cache / eval_val / eval_split / set_vision refuse to run under the new protocol.
"""
import contextlib
import hashlib
import io
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

import config as C
from config import (CKPT_ROOT, CLASSES_DIR, DATA_DIR, LEGACY, MODEL_ID, PKG, SPLITS_DIR, VAL_CAP, VAL_SEED, WORK,
                    all_tasks, data_name, fb_name, is_fb20, task_sets)

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

MODEL = MODEL_ID                      # legacy name
CKPTS = CKPT_ROOT                     # legacy name
if LEGACY:                            # the repo's 2026-09-30 global setting (kept only for the legacy protocol)
    sys.path.insert(0, str(PKG / "code"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ------------------------------------------------------------------------------------------------------------ precision
def set_precision(stage):
    """Set the torch.backends TF32 flags of a config.PRECISION stage ('fb', 'valcache', 'refine', 'legacy')."""
    p = C.PRECISION[stage]
    torch.backends.cuda.matmul.allow_tf32 = p["matmul"]
    torch.backends.cudnn.allow_tf32 = p["cudnn"]
    return p


@contextlib.contextmanager
def precision(stage):
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    set_precision(stage)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def precision_state():
    return {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32}


# ------------------------------------------------------------------------------------------------------------ device
def device_name(index=0):
    """torch.cuda.get_device_name(index), or "cpu" under MB_DEVICE=cpu (tests)."""
    return torch.cuda.get_device_name(index) if C.DEVICE == "cuda" else "cpu"


def device_total_memory(device=None):
    """Total memory (bytes) of a CUDA device; unlimited (inf) under MB_DEVICE=cpu (tests: everything stays 'on device')."""
    if C.DEVICE != "cuda":
        return float("inf")
    return torch.cuda.get_device_properties(torch.device(device if device is not None else C.DEVICE0)).total_memory


# ------------------------------------------------------------------------------------------------------------ data
def class_json(task):
    f = CLASSES_DIR / f"{data_name(task)}.json"
    return json.loads(f.read_text()) if f.exists() else None


def subset_positions(n, cap=None, seed=None, rule=None):
    """Sorted int64 positions of the fixed subset among n split rows.
    ds100split_choice : Ds100Split's rule, np.sort(default_rng(seed).choice(n, cap, replace=False)) only when n > cap;
    legacy_permutation: the repo's 2026-09-30 rule, sorted(default_rng(seed).permutation(n)[:min(cap, n)])."""
    cap = VAL_CAP if cap is None else cap
    seed = VAL_SEED if seed is None else seed
    rule = C.VAL_RULE if rule is None else rule
    if rule == "ds100split_choice":
        if n > cap:
            return np.sort(np.random.default_rng(seed).choice(n, size=cap, replace=False)).astype(np.int64)
        return np.arange(n, dtype=np.int64)
    if rule == "legacy_permutation":
        return np.array(sorted(np.random.default_rng(seed).permutation(n)[: min(cap, n)].tolist()), dtype=np.int64)
    raise ValueError(rule)


class Split(Dataset):
    """One split ('train' | 'val' | 'test') of one task with the strict indices of splits/<task>/<split>.npy.
    Port of dataset100/fb/ds100_fb.Ds100Split (same rows, order, labels and subset rule) on the roots of config.py.
    max_items keeps the fixed subset subset_positions(n, max_items, seed, rule). Items hold copies of the selected
    rows (Ds100Split keeps views into the whole source array; the values are identical).
    Attributes: positions (int64 into <split>.npy), rows (the selected <split>.npy entries (shard, row)), n_split."""

    def __init__(self, task, split, max_items=None, seed=0, rule="ds100split_choice"):
        name = data_name(task)
        self.task, self.split = name, split
        d, s = DATA_DIR / name, SPLITS_DIR / name
        rep = json.loads((s / "report.json").read_text())
        idx = np.load(s / f"{split}.npy")
        self.n_split = len(idx)
        self.positions = (subset_positions(len(idx), max_items, seed, rule) if max_items is not None
                          else np.arange(len(idx), dtype=np.int64))
        idx = idx[self.positions]
        self.rows = idx
        src = "train" if (split == "val" and rep["val_rows_from"] == "train") else split
        cj = class_json(name)
        lv = cj.get("label_values") if cj else None
        lmap = {v: i for i, v in enumerate(lv)} if lv else None
        self.items = []
        npz = next(d.glob("*_224.npz"), None)
        if npz is not None:
            z = np.load(npz)
            x, y = z[f"{src}_images"], z[f"{src}_labels"]
            y = y.reshape(len(y), -1)[:, 0]
            self.items = [(np.array(x[r]), int(y[r])) for _, r in idx]
            del x, y, z
        else:
            shards, tables = rep["shards"][src], {}
            for sh, r in idx:
                if sh not in tables:
                    t = pq.read_table(d / shards[sh])
                    tables[sh] = (t.column("image").to_pylist(), t.column("label").to_pylist())
                self.items.append((tables[sh][0][r], int(tables[sh][1][r])))
            del tables
        if lmap:
            self.items = [(x, lmap[y]) for x, y in self.items]

    def __len__(self):
        return len(self.items)

    def image(self, i):
        """(PIL RGB image, label) = Ds100Split.__getitem__."""
        x, y = self.items[i]
        im = Image.fromarray(x) if isinstance(x, np.ndarray) else Image.open(io.BytesIO(x))
        return im.convert("RGB"), y


class Processed(Dataset):
    """FusionBench ImageClassificationDataset(Split, CLIPProcessor): (pixel_values fp32 [3,H,W], label int)."""

    def __init__(self, split, proc):
        self.split, self.processor = split, proc

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        im, y = self.split.image(i)
        im = im.convert("RGB")                                   # ImageClassificationDataset converts again
        x = self.processor(images=[im], return_tensors="pt")["pixel_values"][0]
        if isinstance(y, bool):
            y = 1 if y else 0
        return x, y


# ------------------------------------------------------------------------------------------------------------ models
_CLIP = {}


def clip_parts(device=None):
    """(pretrained CLIPModel on device, eval; CLIPProcessor) of config.MODEL_ID, cached per process. Used for the
    heads (text tower) and ValCache's visual_projection; never modified. Legacy protocol: + CLIPTokenizer."""
    from transformers import CLIPModel, CLIPProcessor
    device = C.DEVICE if device is None else device
    if device not in _CLIP:
        clip = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
        proc = CLIPProcessor.from_pretrained(MODEL_ID)
        if LEGACY:
            from transformers import CLIPTokenizer
            _CLIP[device] = (clip, proc, CLIPTokenizer.from_pretrained(MODEL_ID))
        else:
            _CLIP[device] = (clip, proc)
    return _CLIP[device]


def processor():
    from transformers import CLIPProcessor
    return CLIPProcessor.from_pretrained(MODEL_ID)


def pretrained_vision_sd(keys="store"):
    """theta_0 as float32 CPU tensors; keys 'store' (encoder.layers...) or 'hf' (vision_model.encoder...).
    MB_RANDOM_INIT=<seed> (tests only): a randomly initialised CLIPVisionModel with the backbone's config instead."""
    from transformers import CLIPVisionConfig, CLIPVisionModel
    seed = os.environ.get("MB_RANDOM_INIT")
    if seed is not None:
        torch.manual_seed(int(seed))
        m = CLIPVisionModel(CLIPVisionConfig.from_pretrained(MODEL_ID))
    else:
        m = CLIPVisionModel.from_pretrained(MODEL_ID)
    sd = m.state_dict() if keys == "hf" else m.vision_model.state_dict()
    return {k: v.detach().float().cpu().clone() for k, v in sd.items()}


def vision_model(device=None):
    """A pretrained CLIPVisionModel of the backbone, eval, on device (load merged weights with load_state_dict)."""
    from transformers import CLIPVisionModel
    return CLIPVisionModel.from_pretrained(MODEL_ID).to(C.DEVICE if device is None else device).eval()


# ------------------------------------------------------------------------------------------------------------ heads
def classnames_and_templates(task):
    """FusionBench's (classnames, template callables) for its 20 tasks (looked up by FusionBench name); for the other
    tasks classes/<task>.json with templates t.format(c), i.e. exactly what ds100_fb._register gives FusionBench."""
    if is_fb20(task):
        from fusion_bench.tasks.clip_classification import get_classnames_and_templates
        return get_classnames_and_templates(fb_name(task))
    j = class_json(task)
    assert j is not None, f"no {CLASSES_DIR}/{data_name(task)}.json"
    return j["classnames"], [(lambda t: (lambda c: t.format(c)))(t) for t in j["templates"]]


@torch.no_grad()
def zero_shot_heads(tasks, device=None):
    """{task: zero-shot head [C, proj_dim] float32 on device}: FusionBench HFCLIPClassifier.set_classification_task on
    the pretrained CLIPModel (= the taskpool's classifier.zeroshot_weights = reforge_fb.zero_shot_heads)."""
    from fusion_bench.models.hf_clip import HFCLIPClassifier
    device = C.DEVICE if device is None else device
    clip, proc = clip_parts(device)[:2]
    clf = HFCLIPClassifier(clip, processor=proc)
    out = {}
    with precision("valcache"):            # text tower with matmul TF32 off (the taskpool's and cmd_refine's state)
        for t in tasks:
            clf.set_classification_task(*classnames_and_templates(t))
            out[data_name(t)] = clf.zeroshot_weights.detach().float().to(device)
    return out


def heads_spec_sha256(tasks):
    h = hashlib.sha256()
    for t in tasks:
        cn, tp = classnames_and_templates(t)
        h.update(json.dumps([data_name(t), list(cn), [f("{}") for f in tp]]).encode())
    return h.hexdigest()


def heads(device=None, tasks=None):
    """Zero-shot heads {data name: tensor} of `tasks` (default all 100), cached in WORK/heads.pt; the cache records
    model id, task list and a hash of the class names / templates and is refused if any of them changed. The file is
    written atomically (tmp + rename): concurrent runners on a shared WORK never see a partial heads.pt."""
    device = C.DEVICE if device is None else device
    if LEGACY:
        return _legacy_heads(device)
    tasks = [data_name(t) for t in (tasks or all_tasks())]
    f = WORK / "heads.pt"
    meta = {"model_id": MODEL_ID, "tasks": all_tasks(), "spec_sha256": heads_spec_sha256(all_tasks())}
    if f.exists():
        blob = torch.load(f)
        assert blob["meta"] == meta, f"{f} was built for another model / task list / class spec"
        return {t: blob["heads"][t].to(device) for t in tasks}
    hd = zero_shot_heads(all_tasks(), device)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.tmp{os.getpid()}.{socket.gethostname()}")
    torch.save({"meta": meta, "heads": {k: v.cpu() for k, v in hd.items()}}, tmp)
    os.replace(tmp, f)                     # atomic; two writers produce identical files (same model, tasks, spec)
    return {t: hd[t] for t in tasks}


# ------------------------------------------------------------------------------------------------------------ val caches
def val_cache_path(task):
    return WORK / "valcache" / f"{data_name(task)}.pt"


def build_val_task(task, proc=None, workers=8, batch=256, split=None):
    """The fixed val subset of one task: {"pixels": fp32 [n,3,H,W], "labels": int64 [n], "positions" (into val.npy),
    "rows" (the val.npy entries), "n_val", "cap", "seed", "rule", ...}, decoded through Processed(Split) in a
    DataLoader as reforge_fb.ValCache does (batch size / workers do not change the values). `split`: an already
    built Split(task, "val", VAL_CAP, VAL_SEED, VAL_RULE) (tests)."""
    proc = proc or processor()
    sp = split if split is not None else Split(task, "val", max_items=VAL_CAP, seed=VAL_SEED, rule=C.VAL_RULE)
    xs, ys = [], []
    for x, y in DataLoader(Processed(sp, proc), batch_size=batch, num_workers=workers):
        xs.append(x)
        ys.append(torch.as_tensor(y))
    X, Y = torch.cat(xs), torch.cat(ys).long()
    assert X.dtype == torch.float32 and len(X) == len(sp.positions)
    return {"task": data_name(task), "pixels": X, "labels": Y, "positions": torch.from_numpy(sp.positions),
            "rows": torch.from_numpy(np.asarray(sp.rows, dtype=np.int64)), "n_val": sp.n_split, "cap": VAL_CAP,
            "seed": VAL_SEED, "rule": C.VAL_RULE, "model_id": MODEL_ID, "splits_dir": str(SPLITS_DIR)}


_VALMEM = {}


def load_val(task, dtype=torch.float32, memo=True):
    """(pixels in dtype, labels int64, positions) of a task's val subset from WORK/valcache (build_caches.py).
    fp16 = the fp32 cache .half(), exactly reforge_fb.ValCache's x.half()."""
    t = data_name(task)
    blob = _VALMEM.get(t)
    if blob is None:
        blob = torch.load(val_cache_path(t))
        assert (blob["cap"], blob["rule"], blob["seed"], blob["model_id"]) == (VAL_CAP, C.VAL_RULE, VAL_SEED, MODEL_ID), \
            f"{val_cache_path(t)} was built with another protocol / model"
        if memo:
            _VALMEM[t] = blob
    return blob["pixels"].to(dtype), blob["labels"], blob["positions"]


class ValCache:
    """Port of dataset100/fb/reforge_fb.ValCache: the val subsets of `tasks` as fp16, on the GPU when they fit in
    gpu_bytes (default 0.3 x GPU memory) else pinned host memory; score() is verbatim (bf16 autocast, batch 1024,
    argmax of normalised image embedding @ head^T, accuracies in percent, mean over tasks in task order; dict keys are
    data names). `source(task) -> (fp16 pixels, int64 labels)` defaults to the build_caches.py files."""

    def __init__(self, tasks, device, gpu_bytes=None, source=None):
        source = source or (lambda t: load_val(t, torch.float16, memo=False)[:2])
        if gpu_bytes is None:
            gpu_bytes = C.VALCACHE_GPU_FRACTION * device_total_memory(device)
        self.device, self.data = device, {}
        self.autocast = torch.device(device).type                # "cuda" (the reference); "cpu" only in tests
        for task in tasks:
            x, y = source(task)
            assert x.dtype == torch.float16 and y.dtype == torch.int64
            self.data[data_name(task)] = [x, y]
        total = sum(x.numel() * 2 for x, _ in self.data.values())
        self.on_gpu = total <= gpu_bytes
        for v in self.data.values():
            v[0] = v[0].to(device) if self.on_gpu else v[0].pin_memory()
            v[1] = v[1].to(device)
        print(f"[val] {len(self.data)} tasks, {sum(len(y) for _, y in self.data.values())} images, "
              f"{total / 2**30:.1f} GiB on {'GPU' if self.on_gpu else 'pinned host'}", flush=True)

    @torch.no_grad()
    def score(self, vision, proj, heads, bs=C.VALCACHE_BATCH):
        accs = {}
        for task, (X, Y) in self.data.items():
            correct = 0
            for i in range(0, len(X), bs):
                x = X[i:i + bs].to(self.device, non_blocking=True).float()
                with torch.autocast(self.autocast, dtype=torch.bfloat16):
                    e = proj(vision(pixel_values=x).pooler_output)
                e = e.float()
                e = e / e.norm(dim=-1, keepdim=True)
                correct += ((e @ heads[task].T).argmax(1) == Y[i:i + bs]).sum().item()
            accs[task] = 100.0 * correct / len(X)
        return float(np.mean(list(accs.values()))), accs


# ------------------------------------------------------------------------------------------------------------ FB evaluator
class FBEvaluator:
    """FusionBench CLIPVisionModelTaskPool.evaluate, ported. Own pretrained CLIPModel (as the taskpool's); per task
    FusionBench's HFCLIPClassifier with the evaluated CLIPVisionModel as vision tower and the task's zero-shot head;
    per batch F.cross_entropy -> MeanMetric and torchmetrics multiclass Accuracy on CPU tensors.
    Report = the taskpool's format: {task: {"accuracy", "loss"}, ..., "average": {"accuracy", "loss"}} with FusionBench
    task names as keys (fb_keys=True), so reports compare 1:1 with the B/32 records.
    val : cached fp32 pixels (WORK/valcache, or val_source) in batches of 128 in cache order;
    test: Processed(Split(task, "test")) in DataLoader(batch 128, 8 workers, pin_memory, no shuffle), as the taskpool.
    Run it under precision stage 'fb'."""

    def __init__(self, device=None, hd=None, val_source=None, batch=C.FB_EVAL_BATCH, workers=C.FB_EVAL_WORKERS):
        from fusion_bench.models.hf_clip import HFCLIPClassifier
        from transformers import CLIPModel
        device = C.DEVICE if device is None else device
        self.device, self.batch, self.workers = device, batch, workers
        self.clip = CLIPModel.from_pretrained(MODEL_ID).to(device)
        self.clip.requires_grad_(False)
        self.clip.eval()
        self.proc = processor()
        self.hd = hd if hd is not None else heads(device)
        self.val_source = val_source or (lambda t: load_val(t, torch.float32)[:2])
        self.HF = HFCLIPClassifier

    def _batches(self, task, split):
        if split == "val":
            X, Y = self.val_source(task)
            for i in range(0, len(X), self.batch):
                yield X[i:i + self.batch], Y[i:i + self.batch]
        else:
            ds = Processed(Split(task, split), self.proc)
            yield from DataLoader(ds, batch_size=self.batch, num_workers=self.workers, pin_memory=C.DEVICE == "cuda",
                                  drop_last=False, shuffle=False)

    @torch.no_grad()
    def evaluate(self, model, tasks, split="val", fb_keys=True):
        from torchmetrics import Accuracy, MeanMetric
        self.clip.vision_model = model                      # taskpool.evaluate: replace the vision encoder
        clf = self.HF(self.clip, processor=self.proc).to(self.device)
        clf.eval()
        report = {}
        for task in tasks:
            t = data_name(task)
            clf.zeroshot_weights = self.hd[t]
            accuracy = Accuracy(task="multiclass", num_classes=self.hd[t].shape[0])
            loss_metric = MeanMetric()
            for inputs, targets in self._batches(t, split):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                logits = clf(inputs, return_image_embeds=True, return_dict=True, task_name=fb_name(t))["logits"]
                loss_metric.update(F.cross_entropy(logits, targets).detach().cpu())
                accuracy(logits.detach().cpu(), targets.detach().cpu())
            report[fb_name(t) if fb_keys else t] = {"accuracy": accuracy.compute().item(), "loss": loss_metric.compute().item()}
        accs = [v["accuracy"] for v in report.values()]
        losses = [v["loss"] for v in report.values()]
        report["average"] = {"accuracy": sum(accs) / len(accs), "loss": sum(losses) / len(losses)}
        return report


# ------------------------------------------------------------------------------------------------------------ tv store
class TVStore:
    """Task-vector store written by build_tv_store.py: tv/<key>.npy float32 (n_tasks, *shape) in manifest task order,
    tv/pretrained.pt (theta_0, store keys), tv/manifest.json. mode 'memory' (default, config.TV_MODE) reads each key
    file once into RAM; 'memmap' reads only the requested rows per call."""

    def __init__(self, root=None, mode=None):
        self.root = Path(root) if root else WORK / "tv"
        self.mode = mode or C.TV_MODE
        self.man = json.loads((self.root / "manifest.json").read_text())
        self.tasks, self.keys = self.man["tasks"], self.man["keys"]
        self._mem = {}

    def theta0(self):
        return torch.load(self.root / "pretrained.pt")

    def row_index(self, tasks):
        missing = [t for t in tasks if data_name(t) not in self.man["filled"]]
        assert not missing, f"task-vector rows not filled yet: {missing}"
        return [self.tasks.index(data_name(t)) for t in tasks]

    def rows(self, key, rows):
        if self.mode == "memory":
            if key not in self._mem:
                self._mem[key] = np.load(self.root / f"{key}.npy")
            a = self._mem[key]
        else:
            a = np.load(self.root / f"{key}.npy", mmap_mode="r")
        return torch.from_numpy(np.ascontiguousarray(a[rows]))


# ------------------------------------------------------------------------------------------------------------ legacy API
def _need_legacy(fn):
    if not LEGACY:
        raise RuntimeError(f"common.{fn} belongs to the repo's 2026-09-30 protocol (<=256 val images, TF32); set "
                           "MB_PROTOCOL=legacy_val256 to use it, or use FBEvaluator / ValCache")


def settings():
    """{"20", "50", "100"} task lists (legacy name of config.task_sets)."""
    return task_sets()


def head_spec(task):
    p = PKG / "classes_fb" / f"{task}.json"
    if not p.exists():
        p = PKG / "classes" / f"{task}.json"
    return json.loads(p.read_text())


def label_map(task):
    s = head_spec(task)
    return {v: i for i, v in enumerate(s["label_values"])} if "label_values" in s else None


def _legacy_heads(device="cuda"):
    f = WORK / "heads.pt"
    if f.exists():
        return {k: v.to(device) for k, v in torch.load(f).items()}
    import train_clip as tc
    clip, _, tok = clip_parts(device)
    out = {}
    for t in all_tasks():
        s = head_spec(t)
        out[t] = tc.zero_shot_head(clip, tok, s["classnames"], s["templates"], device).float().cpu()
    torch.save(out, f)
    return {k: v.to(device) for k, v in out.items()}


_VAL = {}


def val_cache(task):
    """legacy: (pixel_values float32, labels int64, idx) of the <=256-image val subset; WORK/valcache/<task>.pt."""
    _need_legacy("val_cache")
    if task in _VAL:
        return _VAL[task]
    f = WORK / "valcache" / f"{task}.pt"
    if f.exists():
        _VAL[task] = torch.load(f)
        return _VAL[task]
    import train_clip as tc
    _, proc, _ = clip_parts("cuda")
    ds = tc.Split(task, ["val"], proc, label_map(task))
    idx = subset_positions(len(ds), 256, 0, "legacy_permutation").tolist()
    xs, ys = zip(*[ds[i] for i in idx])
    out = (torch.stack(xs).float(), torch.tensor(ys, dtype=torch.long), idx)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, f)
    return out


@torch.no_grad()
def set_vision(sd, device="cuda"):
    _need_legacy("set_vision")
    clip = clip_parts(device)[0]
    clip.vision_model.load_state_dict(sd)
    return clip


@torch.no_grad()
def logits(clip, head, x):
    img = clip.visual_projection(clip.vision_model(pixel_values=x)[1])
    img = img / img.norm(p=2, dim=-1, keepdim=True)
    return clip.logit_scale.exp() * img @ head.t()


@torch.no_grad()
def eval_val(clip, tasks, hd, device="cuda", bs=256):
    _need_legacy("eval_val")
    out = {}
    for t in tasks:
        x, y, _ = val_cache(t)
        correct = 0
        for i in range(0, len(x), bs):
            p = logits(clip, hd[t], x[i:i + bs].to(device, non_blocking=True)).argmax(-1).cpu()
            correct += int((p == y[i:i + bs]).sum())
        out[t] = correct / len(x)
    return out


@torch.no_grad()
def eval_split(clip, task, hd, split="test", device="cuda", bs=256, workers=8):
    _need_legacy("eval_split")
    import train_clip as tc
    _, proc, _ = clip_parts(device)
    ds = tc.Split(task, [split], proc, label_map(task))
    correct = n = 0
    for x, y in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers):
        p = logits(clip, hd[task], x.to(device)).argmax(-1).cpu()
        correct += int((p == y).sum()); n += len(y)
    return correct / max(n, 1)
