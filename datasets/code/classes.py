#!/usr/bin/env python3
"""Class names and prompt templates for the zero-shot heads of the 80 self-trained tasks (2026-09-29).

Templates follow FusionBench: a task with its own file in fusion_bench/tasks/clip_classification (CUB-200,
Tiny-ImageNet among ours) uses that file's class names and templates; every other task uses FusionBench's
default template ["a photo of a {}"] (hf_clip.default_templates). Class names come from the data (ClassLabel
names / clip-benchmark classnames.txt / archive folder names) and are made readable (underscores, numeric
prefixes, codes); names the data lacks come from the official sources noted below.
Output: classes/<task>.json {"classnames": [...], "templates": [...], "source": "..."}"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FB = Path(sys.argv[1]) if len(sys.argv) > 1 else None      # folder with the downloaded FusionBench/MedMNIST/IP102 files
OUT = ROOT / "classes"
OUT.mkdir(exist_ok=True)
DEFAULT_TEMPLATES = ["a photo of a {}"]

GALAXY10 = ["disturbed galaxy", "merging galaxy", "round smooth galaxy", "in-between round smooth galaxy",
            "cigar shaped smooth galaxy", "barred spiral galaxy", "unbarred tight spiral galaxy",
            "unbarred loose spiral galaxy", "edge-on galaxy without bulge", "edge-on galaxy with bulge"]
CASSAVA = {"cbb": "cassava bacterial blight", "cbsd": "cassava brown streak disease", "cgm": "cassava green mottle",
           "cmd": "cassava mosaic disease", "healthy": "healthy cassava leaf"}
CHESS = {"b": "black", "w": "white"}
PIECE = {"B": "bishop", "K": "king", "N": "knight", "P": "pawn", "Q": "queen", "R": "rook"}
MANUAL = {
    "brain_hemorrhage": ["brain CT without hemorrhage", "brain CT with hemorrhage"],
    "eeg_seizure_spectrogram": ["background EEG spectrogram", "seizure EEG spectrogram"],
    "person_presence": ["scene without a person", "scene with a person"],
}


def tidy(s):
    s = str(s)
    s = re.sub(r"^\d+[.\-_ ]+", "", s)                  # 001.Black_footed_Albatross, 1-notumor
    s = s.replace("___", " ").replace("__", " ").replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fb_file(name):
    """classnames / templates from a FusionBench task file. Literal assignments are read with literal_eval;
    derived ones (list comprehensions over those literals) are evaluated with no builtins; templates are
    lambdas `lambda c: f"...{c}..."`, turned into format strings; `from .imagenet import templates` is followed."""
    env, out = {}, {}
    src = (FB / f"{name}.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.ImportFrom) and node.module == "imagenet":
            out.update({k: v for k, v in fb_file("imagenet").items() if k in ("templates", "late_binding_note")})
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            n = node.targets[0].id
            if n == "templates":
                if isinstance(node.value, ast.ListComp):
                    # `[lambda c: prompt.format(c) for prompt in X]`: late binding makes every lambda use X[-1];
                    # FusionBench therefore effectively uses only the last template (reproduced as such).
                    out["templates"] = [env[node.value.generators[0].iter.id][-1]]
                    out["late_binding_note"] = f"only the last of {len(env[node.value.generators[0].iter.id])} templates is effective"
                else:
                    out["templates"] = [ast.unparse(e.body)[1:].strip("'\"").replace("{c}", "{}") for e in node.value.elts]
                continue
            try:
                env[n] = ast.literal_eval(node.value)
            except ValueError:
                try:
                    env[n] = eval(compile(ast.Expression(node.value), name, "eval"), {"__builtins__": {"str": str, "range": range, "list": list, "dict": dict, "zip": zip}, **env})
                except Exception:
                    pass                                   # unrelated helper objects (OrderedDict tables, ...)
    if "classnames" in env:
        out["classnames"] = env["classnames"]
    return out


def medmnist_names():
    src = (FB / "medmnist_info.py").read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "INFO":
            info = ast.literal_eval(node.value)
            return {k: [info[k]["label"][str(i)] for i in range(len(info[k]["label"]))] for k in info}
    raise RuntimeError("INFO not found")


def main():
    sys.path.insert(0, str(ROOT / "code"))
    from spec import S
    fb20 = {"sun397", "stanford_cars", "resisc45", "eurosat", "svhn", "gtsrb", "mnist", "dtd", "oxford_flowers102", "pcam",
            "fer2013", "oxford_pets", "stl10", "cifar100", "cifar10", "food101", "fashion_mnist", "emnist_letters", "kmnist", "rendered_sst2"}
    med = medmnist_names()
    ip102 = [re.sub(r"^\d+\s+", "", l).strip() for l in (FB / "ip102_classes.txt").read_text().splitlines() if l.strip()]
    todo = []
    for t, sp in S.items():
        if t in fb20:
            continue
        m = ROOT / "data" / t / "meta.json"
        if not m.exists():
            todo.append(t)
            continue
        meta = json.loads(m.read_text())
        names, templates, source = meta.get("class_names"), DEFAULT_TEMPLATES, "data"
        if t == "cub200":
            f = fb_file("cub_200_2011"); names, templates, source = f["classnames"], f["templates"], "FusionBench cub_200_2011.py"
        elif t == "tiny_imagenet":
            f = fb_file("tiny_imagenet"); names, templates = f["classnames"], f["templates"]
            source = "FusionBench tiny_imagenet.py (" + f.get("late_binding_note", "") + ")"
        elif sp.get("kind") == "medmnist":
            names, source = med[t], "MedMNIST info.py"
        elif t == "ip102_insects":
            names, source = ip102, "IP102 classes.txt (official)"
        elif t == "galaxy10_decals":
            names, source = GALAXY10, "Galaxy10 DECaLS documentation"
        elif t == "cassava":
            names, source = [CASSAVA[c] for c in names], "iCassava 2019 class codes"
        elif t == "chess_pieces":
            names = ["empty square" if c == "xx" else f"{CHESS[c[0]]} {PIECE[c[1]]}" for c in names]
        elif t == "clevr_distance":
            # clip-benchmark's classnames.txt has an empty 4th line (6 bins); name it instead of dropping it
            names, source = ["very nearby", "nearby", "near", "moderately distant", "distant", "very distant"], "clip-benchmark classnames.txt, empty 4th name filled"
        elif t == "fairface_age":
            names = [f"person aged {c}" for c in names]
        elif t == "caltech256":
            cn = meta.get("class_names_from_text") or {}
            label_values = sorted(int(k) for k in cn)
            names, source = [cn[str(v)] for v in label_values], "text column of the data (labels 1..257)"
        elif t in MANUAL:
            names, source = MANUAL[t], "manual (binary labels 0/1)"
        if not names:
            todo.append(t)
            continue
        names = [tidy(n) for n in names] if source in ("data",) else names
        rec = {"classnames": names, "templates": templates, "source": source}
        if t == "caltech256":
            rec["label_values"] = label_values          # raw label value of each class, in classnames order
        elif sp.get("kind") != "medmnist":
            # keep only classes that occur in the data (butterflies100 holds 34 of its 100 names, tomato_leaf 9 of 10)
            import pyarrow.parquet as pq
            present = set()
            for f in (ROOT / "data" / t).glob("*.parquet"):
                present.update(pq.read_table(f, columns=["label"]).column("label").to_pylist())
            present = sorted(v for v in present if v >= 0)      # -1 = not annotated (dropped by split.py)
            if present != list(range(len(names))) and present and max(present) < len(names):
                rec["label_values"] = present
                rec["classnames"] = [names[v] for v in present]
                rec["note"] = f"{len(present)} of {len(names)} named classes occur in the data"
        (OUT / f"{t}.json").write_text(json.dumps(rec, indent=1))
    print("written", len(list(OUT.glob("*.json"))), "| still missing:", todo)


if __name__ == "__main__":
    main()
