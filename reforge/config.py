"""Configuration of the merging benchmark (port of the original ViT-B/32 scheme, 2026-10-01).

One code base for both backbones. Everything that differs between ViT-B/32 and ViT-L/14, or between data versions
and machines, is resolved here from environment variables; nothing else in merging_benchmark/ may hard-code a model
id, a layer count, a path or a task list.

Environment variables (all optional; defaults give the L/14 run with the package data):
  BACKBONE        b32 | l14                      (default l14)
  MB_DATA         v3 | v1                        data / task-set version (default v3 = the revised package)
  MB_PROTOCOL     ours | legacy_val256           ours = the B/32 scheme (default); legacy_val256 = the repo's
                                                 2026-09-30 L/14 protocol (<=256 val images by permutation, global
                                                 TF32, repo 50-set), kept so the old numbers can be re-run
  MB_DATA_ROOT    package-shaped root with data/<task>, splits/<task>, classes/<task>.json
  MB_SPLITS_DIR   override of <MB_DATA_ROOT>/splits (B/32 v1 reproduction: dataset100/splits)
  MB_CLASSES_DIR  override of <MB_DATA_ROOT>/classes
  MB_CKPT_ROOT    fine-tuned experts: <MB_CKPT_ROOT>/<task>/vision_model/{config.json,model.safetensors}
  MB_TASKSETS     JSON file with keys "20", "50", "100" (task names: data names or FusionBench names)
  MB_WORK_ROOT    parent of the work dirs (default ~/clip100_merge_port); MB_WORK overrides the work dir itself
  MB_RUNS         results root of every stage (baselines and ReForge; default <work>/runs) = config.RUNS
  MB_TV_MODE      memory | memmap                how the task-vector store is read (default memory)
  MB_DEVICE       cuda (default) | cpu           compute device of every entry point; cpu = tests only (tests/toy_e2e.py)
  MB_MODEL_ID     tests only: a local directory with a (tiny) CLIPModel + CLIPProcessor used instead of the backbone's
                  model id (no download); its vision tower must have the backbone's layer count

Defaults per (BACKBONE, MB_DATA):
  l14 v3 : package root CLIP100_PKG (~/clip100_train_2026-09-29/clip100_train), ckpts <pkg>/ckpts/clip-vit-large-patch14,
           tasksets/tasksets_v3.json (= dataset100/code/v3/tasksets_v3_proposed.json, byte-identical copy)
  b32 v1 : dataset100 (data, splits, classes), ckpts dataset100/ckpts/clip-vit-base-patch32 ("clean" experts),
           tasksets/tasksets_b32_v1.json (= dataset100/fb/configs/tasksets.json, byte-identical copy)
  b32 v3 : dataset100/root_v3 (splits -> splits_v3), ckpts dataset100/ckpts_v3/clip-vit-base-patch32, tasksets_v3
  l14 v1 : not defined (no v1 L/14 experts)

Task names. Internally every task is called by its data-directory name (package convention: stanford_cars,
oxford_pets, rendered_sst2). FusionBench names (stanford-cars, oxford-iiit-pet, rendered-sst2) are used only to look up
FusionBench's own class names / templates for its 20 tasks and to compare with B/32 records (fb_name / data_name).
"""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------------- backbone
BACKBONES = {
    "b32": {"model_id": "openai/clip-vit-base-patch32", "layers": 12, "width": 768, "mlp": 3072, "heads": 12, "patch": 32,
            "tokens": 50, "proj_dim": 512, "ckpt_subdir": "clip-vit-base-patch32"},
    "l14": {"model_id": "openai/clip-vit-large-patch14", "layers": 24, "width": 1024, "mlp": 4096, "heads": 16, "patch": 14,
            "tokens": 257, "proj_dim": 768, "ckpt_subdir": "clip-vit-large-patch14"},
}
BACKBONE = os.environ.get("BACKBONE", "l14")
assert BACKBONE in BACKBONES, BACKBONE
BB = BACKBONES[BACKBONE]
MODEL_ID = os.environ.get("MB_MODEL_ID") or BB["model_id"]      # MB_MODEL_ID: tests only (tests/toy_e2e.py)
NUM_LAYERS = BB["layers"]

# Compute device of every entry point. "cuda" (default) is the only production setting; "cpu" exists for the CPU toy
# run of the whole job DAG (tests/toy_e2e.py) and changes nothing else.
DEVICE = os.environ.get("MB_DEVICE", "cuda")
assert DEVICE in ("cuda", "cpu"), DEVICE
DEVICE0 = "cuda:0" if DEVICE == "cuda" else "cpu"            # the "cuda:0" of reforge_fb / measure.py

DATA_VERSION = os.environ.get("MB_DATA", "v3")
assert DATA_VERSION in ("v1", "v3"), DATA_VERSION
PROTOCOL = os.environ.get("MB_PROTOCOL", "ours")
assert PROTOCOL in ("ours", "legacy_val256"), PROTOCOL
LEGACY = PROTOCOL == "legacy_val256"

# ---------------------------------------------------------------------------------------------------------------- segments
SEGMENTS = ("first", "mid", "last")
MODULE_TYPES = ("attn_in", "attn_out", "mlp_fc", "mlp_proj")


def segment_of_layer(i, num_layers=None):
    """Index 0/1/2 of the third of the encoder that layer i belongs to: min(3 i // L, 2).
    L = 12: 0-3 / 4-7 / 8-11 (reforge_fb.SEGMENTS); L = 24: 0-7 / 8-15 / 16-23 (reforge_core.segment_of_layer)."""
    L = NUM_LAYERS if num_layers is None else num_layers
    assert 0 <= int(i) < L, (i, L)
    return min(3 * int(i) // L, 2)


def segment_name(i, num_layers=None):
    return SEGMENTS[segment_of_layer(i, num_layers)]


def segment_layers(num_layers=None):
    """{"first": range, "mid": range, "last": range} (the B/32 SEGMENTS dict for L = 12)."""
    L = NUM_LAYERS if num_layers is None else num_layers
    return {s: range(min(i for i in range(L) if segment_of_layer(i, L) == k), max(i for i in range(L) if segment_of_layer(i, L) == k) + 1)
            for k, s in enumerate(SEGMENTS)}


# Key conventions. The task-vector store (tv/) and merged vectors use CLIPVisionTransformer keys ("encoder.layers.N...",
# as model.vision_model.state_dict()); anchors / ReForge outputs use CLIPVisionModel keys ("vision_model.encoder...").
STORE_LAYER_RE = r"^encoder\.layers\.(\d+)\."
HF_PREFIX = "vision_model."


def to_hf_keys(sd):
    return {HF_PREFIX + k: v for k, v in sd.items()}


def to_store_keys(sd):
    assert all(k.startswith(HF_PREFIX) for k in sd), "expected CLIPVisionModel keys"
    return {k[len(HF_PREFIX):]: v for k, v in sd.items()}


# ---------------------------------------------------------------------------------------------------------------- aliases
# FusionBench task name -> data / split / checkpoint directory name (dataset100/fb/ds100_fb.FB20, same order = FB20 order)
FB20 = {"sun397": "sun397", "stanford-cars": "stanford_cars", "resisc45": "resisc45", "eurosat": "eurosat", "svhn": "svhn",
        "gtsrb": "gtsrb", "mnist": "mnist", "dtd": "dtd", "oxford_flowers102": "oxford_flowers102", "pcam": "pcam",
        "fer2013": "fer2013", "oxford-iiit-pet": "oxford_pets", "stl10": "stl10", "cifar100": "cifar100", "cifar10": "cifar10",
        "food101": "food101", "fashion_mnist": "fashion_mnist", "emnist_letters": "emnist_letters", "kmnist": "kmnist",
        "rendered-sst2": "rendered_sst2"}
_FB_OF_DATA = {v: k for k, v in FB20.items()}


def data_name(task):
    """FusionBench or data name -> data name."""
    return FB20.get(task, task)


def fb_name(task):
    """data or FusionBench name -> the name FusionBench uses for it (unchanged for the 80 non-FusionBench tasks)."""
    return _FB_OF_DATA.get(task, task)


def is_fb20(task):
    return data_name(task) in _FB_OF_DATA


# ---------------------------------------------------------------------------------------------------------------- roots
B32_ROOT = Path(os.environ.get("MB_DS100", "dataset100"))
PKG = Path(os.environ.get("CLIP100_PKG", Path.home() / "clip100_train_2026-09-29/clip100_train"))
_DEFAULTS = {
    ("l14", "v3"): {"root": PKG, "ckpts": PKG / "ckpts" / "clip-vit-large-patch14", "tasksets": HERE / "tasksets" / "tasksets_v3.json"},
    ("b32", "v1"): {"root": B32_ROOT, "ckpts": B32_ROOT / "ckpts" / "clip-vit-base-patch32",
                    "tasksets": HERE / "tasksets" / "tasksets_b32_v1.json"},
    ("b32", "v3"): {"root": B32_ROOT / "root_v3", "ckpts": B32_ROOT / "ckpts_v3" / "clip-vit-base-patch32",
                    "tasksets": HERE / "tasksets" / "tasksets_v3.json"},
}
_D = _DEFAULTS.get((BACKBONE, DATA_VERSION))
if LEGACY:   # the repo's 2026-09-30 L/14 layout: package root, work dir ~/clip100_merge
    _D = {"root": PKG, "ckpts": PKG / "ckpts" / "clip-vit-large-patch14", "tasksets": None}
assert _D is not None or all(os.environ.get(v) for v in ("MB_DATA_ROOT", "MB_CKPT_ROOT", "MB_TASKSETS")), \
    f"no defaults for BACKBONE={BACKBONE} MB_DATA={DATA_VERSION}; set MB_DATA_ROOT, MB_CKPT_ROOT, MB_TASKSETS"
_D = _D or {}


def _path(var, default):
    v = os.environ.get(var)
    return Path(v) if v else (Path(default) if default is not None else None)


DATA_ROOT = _path("MB_DATA_ROOT", _D.get("root"))
DATA_DIR = DATA_ROOT / "data"
SPLITS_DIR = _path("MB_SPLITS_DIR", DATA_ROOT / "splits")
CLASSES_DIR = _path("MB_CLASSES_DIR", DATA_ROOT / "classes")
CKPT_ROOT = _path("MB_CKPT_ROOT", _D.get("ckpts"))
TASKSETS_FILE = _path("MB_TASKSETS", _D.get("tasksets"))
VARIANT = f"{BACKBONE}_{DATA_VERSION}" + ("_legacy_val256" if LEGACY else "")
WORK_ROOT = _path("MB_WORK_ROOT", Path.home() / "clip100_merge_port")
WORK = _path("MB_WORK", (Path.home() / "clip100_merge") if LEGACY else WORK_ROOT / VARIANT)
# Results of every stage live under RUNS (the one place for result paths; baselines_jobs / aggregate / eval_job /
# extra_baselines / reforge_pp / measure_pp / pipeline all use it):
#   RUNS/<n>/tuned_<m>/..., RUNS/<n>/<default row>/..., RUNS/<n>/reforge/<run>/..., RUNS/measure_1a/<n>_<m>.json,
#   RUNS/measure_rounds/<n>_<m>_<S>_g0.5_r<k>/<n>_<m>.json, RUNS/beta_shuffle/<n>_<m>_perm<k>.json
RUNS = _path("MB_RUNS", WORK / "runs")
TV_MODE = os.environ.get("MB_TV_MODE", "memory")
assert TV_MODE in ("memory", "memmap"), TV_MODE


def ckpt_dir(task):
    """Directory loadable with CLIPVisionModel.from_pretrained."""
    return CKPT_ROOT / data_name(task) / "vision_model"


# ---------------------------------------------------------------------------------------------------------------- protocol
# Val subset: <= VAL_CAP images per task. ours = Ds100Split(max_items=1000, seed=0):
#   positions = np.sort(np.random.default_rng(0).choice(n, 1000, replace=False)) if n > 1000 else all n,
# applied to the rows of splits/<task>/val.npy. legacy_val256 = sorted(default_rng(0).permutation(n)[:min(256, n)]).
VAL_CAP = 256 if LEGACY else 1000
VAL_SEED = 0
VAL_RULE = "legacy_permutation" if LEGACY else "ds100split_choice"

# Precision per stage (torch.backends flags; set with common.set_precision(stage)):
#   fb       : FusionBench taskpool semantics (grids, finalize, default rows, pretrained, test of baselines): fp32 pixels,
#              fp32 model, matmul TF32 off, cuDNN TF32 at the torch default (on), batch 128
#   valcache : ReForge BO / anchor val / measure (reforge_fb.ValCache): fp16 pixels, bf16 autocast, batch 1024, both off
#   refine   : ReForge collect / solve / final taskpool test (reforge_fb.cmd_refine): both off, fp32 solves
#   legacy   : the repo's 2026-09-30 global setting: both on
PRECISION = {"fb": {"matmul": False, "cudnn": True}, "valcache": {"matmul": False, "cudnn": False},
             "refine": {"matmul": False, "cudnn": False}, "legacy": {"matmul": True, "cudnn": True}}
FB_EVAL_BATCH = 128
FB_EVAL_WORKERS = 8
VALCACHE_BATCH = 1024
VALCACHE_GPU_FRACTION = 0.3


# ---------------------------------------------------------------------------------------------------------------- task sets
def _legacy_settings():
    """The repo's 2026-09-30 sets (code/tasks_*.txt of the package; 50 = FB20 + sorted default_rng(0) pick of 30)."""
    import numpy as np
    all100 = (PKG / "code/tasks_all100.txt").read_text().split()
    fb20 = (PKG / "code/tasks_fb20.txt").read_text().split()
    others = [t for t in all100 if t not in fb20]
    pick = sorted(np.random.default_rng(0).choice(len(others), 30, replace=False).tolist())
    return {"20": fb20, "50": fb20 + [others[i] for i in pick], "100": all100}


def task_sets():
    """{"20": [...], "50": [...], "100": [...]} in file order, data names. 20 = FB20 order, 100 = store order."""
    if LEGACY:
        return _legacy_settings()
    raw = json.loads(Path(TASKSETS_FILE).read_text())
    out = {k: [data_name(t) for t in raw[k]] for k in ("20", "50", "100")}
    assert out["20"] == list(FB20.values()), "the 20-task set must be FB20 in FusionBench order"
    for k, v in out.items():
        assert len(v) == int(k) and len(set(v)) == len(v), k
    assert set(out["20"]) <= set(out["50"]) <= set(out["100"]), "sets must be nested"
    # t814 (2026-10-22, B/32 D2, user-approved option a1): optional small sets "8" / "14" = the first 8 / 14 tasks of
    # the 20-task list (the cross-method bundle's T=8/14 sets); used only for RegMean / LOT batches 1 (sweep), 5, 6.
    for k in SMALL_SETS:
        if k in raw:
            out[k] = [data_name(t) for t in raw[k]]
            assert out[k] == out["20"][:int(k)], f"set {k} must be the first {k} tasks of the 20-task set"
    return out


SMALL_SETS = ("8", "14")                      # t814: RegMean / LOT only (baselines_jobs.SMALL_SET_METHODS)
ALL_SETS = ("8", "14", "20", "50", "100")


def all_tasks():
    """The 100 tasks in store order (row order of tv/<key>.npy)."""
    return task_sets()["100"]


def describe():
    return {"backbone": BACKBONE, "backbone_spec": BB, "data_version": DATA_VERSION, "protocol": PROTOCOL, "variant": VARIANT,
            "data_root": str(DATA_ROOT), "splits_dir": str(SPLITS_DIR), "classes_dir": str(CLASSES_DIR),
            "ckpt_root": str(CKPT_ROOT), "tasksets": str(TASKSETS_FILE), "work": str(WORK), "runs": str(RUNS),
            "tv_mode": TV_MODE, "device": DEVICE, "model_id": MODEL_ID,
            "val_cap": VAL_CAP, "val_seed": VAL_SEED, "val_rule": VAL_RULE}


if __name__ == "__main__":
    print(json.dumps(describe(), indent=1))
