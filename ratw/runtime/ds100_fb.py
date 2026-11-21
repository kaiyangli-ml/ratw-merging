"""FusionBench glue for the 100-task set (2026-09-29).

Importing this module registers class names / templates for every task with FusionBench's CLIPTemplateFactory
(the 20 FusionBench tasks keep FusionBench's own names and templates) and provides `Ds100Split`, a dataset that
reads our strict splits (dataset100/splits) and yields {"image": PIL.Image, "label": int} as FusionBench's
CLIPDataset expects. All three task sets (20 / 50 / 100) are evaluated through this loader, so every number uses
the same test data (for the 20 FusionBench tasks that is the original test split: only train/val were deduplicated).
"""
import io
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile
from torch.utils.data import Dataset

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(os.environ["RW_DATASET_ROOT"])
CONTRACT = Path(os.environ["RW_SPLITS_ROOT"])
# When set to a dict, every Ds100Split.__getitem__ appends its index to ACCESS[(task, split)] (reforge_fb.py uses this
# to record which train images RegMean's Gram matrices were built from, so ReForge-DA samples disjoint images).
ACCESS = None
# DS100_VARIANT=clean (2026-09-29): the 20 FusionBench tasks use our own FusionBench-recipe checkpoints trained on our
# train split (val held out; the released ones were trained on the full train split, which contains our val), results
# under fb/runs_clean and modelpools configs/modelpool/ds100c_<n>_test.yaml. Unset: released checkpoints, fb/runs.
# DS100_VARIANT=clean2 (2026-09-30): clean checkpoints AND the v2 task sets (four tasks with a different-distribution
# test split or a tiny val replaced in place, gen_configs.py main_v2): configs/tasksets_v2.json, modelpools
# ds100c2_<n>_test.yaml, taskpools ds100v2_<n>[_valsub].yaml, results fb/runs_clean2.
VARIANT = os.environ.get("DS100_VARIANT", "")
assert VARIANT in ("", "clean", "clean2"), VARIANT
RUNS = {"": "runs", "clean": "runs_clean", "clean2": "runs_clean2"}[VARIANT]
MODELPOOL = {"": "ds100", "clean": "ds100c", "clean2": "ds100c2"}[VARIANT]
TASKPOOL = "ds100v2" if VARIANT == "clean2" else "ds100"
TASKSETS = "tasksets_v2.json" if VARIANT == "clean2" else "tasksets.json"

# FusionBench task name -> our data/split directory name, for the 20 FusionBench tasks
FB20 = {"sun397": "sun397", "stanford-cars": "stanford_cars", "resisc45": "resisc45", "eurosat": "eurosat", "svhn": "svhn",
        "gtsrb": "gtsrb", "mnist": "mnist", "dtd": "dtd", "oxford_flowers102": "oxford_flowers102", "pcam": "pcam",
        "fer2013": "fer2013", "oxford-iiit-pet": "oxford_pets", "stl10": "stl10", "cifar100": "cifar100", "cifar10": "cifar10",
        "food101": "food101", "fashion_mnist": "fashion_mnist", "emnist_letters": "emnist_letters", "kmnist": "kmnist",
        "rendered-sst2": "rendered_sst2"}


def data_name(task):
    return FB20.get(task, task)


class Ds100Split(Dataset):
    """One split ('train' | 'val' | 'test') of one task, strict indices from splits/<task>; `max_items` keeps a fixed
    random subset (seed) of the split's rows."""

    def __init__(self, task, split, max_items=None, seed=0):
        name = data_name(task)
        self.task, self.split = task, split
        d, s = ROOT / "data" / name, CONTRACT / "splits" / name
        rep = json.loads((s / "report.json").read_text())
        idx = np.load(s / f"{split}.npy")
        if max_items is not None and len(idx) > max_items:     # fixed random subset (hyper-parameter search on val)
            keep = np.sort(np.random.default_rng(seed).choice(len(idx), size=max_items, replace=False))
            idx = idx[keep]
        src = "train" if (split == "val" and rep["val_rows_from"] == "train") else split
        cls = CONTRACT / "classes" / f"{name}.json"
        lv = json.loads(cls.read_text()).get("label_values") if cls.exists() else None
        lmap = {v: i for i, v in enumerate(lv)} if lv else None
        self.items = []
        npz = next(d.glob("*_224.npz"), None)
        if npz is not None:
            z = np.load(npz)
            x, y = z[f"{src}_images"], z[f"{src}_labels"]
            y = y.reshape(len(y), -1)[:, 0]
            self.items = [(x[r], int(y[r])) for _, r in idx]
        else:
            shards, tables = rep["shards"][src], {}
            for sh, r in idx:
                if sh not in tables:
                    t = pq.read_table(d / shards[sh])
                    tables[sh] = (t.column("image").to_pylist(), t.column("label").to_pylist())
                self.items.append((tables[sh][0][r], int(tables[sh][1][r])))
        if lmap:
            self.items = [(x, lmap[y]) for x, y in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if ACCESS is not None:
            ACCESS.setdefault((self.task, self.split), []).append(int(i))
        x, y = self.items[i]
        im = Image.fromarray(x) if isinstance(x, np.ndarray) else Image.open(io.BytesIO(x))
        return {"image": im.convert("RGB"), "label": y}


def _register():
    from fusion_bench.tasks.clip_classification import CLIPTemplateFactory
    known = set(CLIPTemplateFactory.get_available_datasets()) if hasattr(CLIPTemplateFactory, "get_available_datasets") else set()
    for f in sorted((CONTRACT / "classes").glob("*.json")):
        task = f.stem
        if task in FB20.values() or task in known:
            continue                               # FusionBench's own names/templates for its 20 tasks
        j = json.loads(f.read_text())
        templates = [(lambda t: (lambda c: t.format(c)))(t) for t in j["templates"]]
        # FusionBench 0.2.33 stores templates under a misspelt key ("temolates") when given classnames/templates, so
        # pass the full dataset_info (its assert also wants classnames/templates alongside it)
        info = {"classnames": j["classnames"], "templates": templates}
        CLIPTemplateFactory.register_dataset(task, dataset_info=info, classnames=j["classnames"], templates=templates)


_register()
