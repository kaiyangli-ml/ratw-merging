#!/usr/bin/env python3
"""Check the self-trained checkpoints (2026-09-29): one row per task with split sizes, zero-shot and fine-tuned
val/test accuracy, and flags:
  NO_GAIN   fine-tuned test <= zero-shot test + 2 points
  GAP       |val - test| > 10 points (val is carved from train unless the task has a published val)
  CHANCE    fine-tuned test < 1.5 x chance (1 / classes)
  MISSING   no result.json yet
Writes RESULTS_<tag>.md next to the ckpts and prints the flagged rows."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = sys.argv[1] if len(sys.argv) > 1 else "clip-vit-base-patch32"
tasks = (ROOT / "code" / "tasks_all100.txt").read_text().split()
rows, flagged = [], []
for t in tasks:
    f = ROOT / "ckpts" / TAG / t / "result.json"
    rep = json.loads((ROOT / "splits" / t / "report.json").read_text()) if (ROOT / "splits" / t / "report.json").exists() else {}
    if not f.exists():
        rows.append(f"| {t} | | | | | | | MISSING |")
        flagged.append((t, "MISSING"))
        continue
    j = json.loads(f.read_text())
    zs, ft, k = j["zero_shot"], j["final"], j["n_classes"]
    flags = []
    if ft["test"] <= zs["test"] + 0.02:
        flags.append("NO_GAIN")
    if abs(ft["val"] - ft["test"]) > 0.10:
        flags.append("GAP")
    if ft["test"] < 1.5 / k:
        flags.append("CHANCE")
    c = j["counts"]
    rows.append(f"| {t} | {k} | {c['train']:,} / {c['val']:,} / {c['test']:,} | {100 * zs['test']:.1f} | {100 * ft['val']:.1f} | "
                f"{100 * ft['test']:.1f} | {100 * (ft['test'] - zs['test']):+.1f} | {' '.join(flags)} |")
    if flags:
        flagged.append((t, " ".join(flags), round(100 * zs["test"], 1), round(100 * ft["val"], 1), round(100 * ft["test"], 1)))
done = sum(1 for t in tasks if (ROOT / "ckpts" / TAG / t / "result.json").exists())
md = [f"# {TAG}: {done}/{len(tasks)} self-trained tasks (FusionBench recipe, strict train/val/test)", "",
      "| task | classes | train / val / test | zero-shot test | fine-tuned val | fine-tuned test | gain | flags |",
      "|---|---|---|---|---|---|---|---|"] + rows
(ROOT / "ckpts" / TAG / f"RESULTS_{TAG}.md").write_text("\n".join(md) + "\n")
print(f"{done}/{len(tasks)} done; flagged:")
for x in flagged:
    print("  ", x)
