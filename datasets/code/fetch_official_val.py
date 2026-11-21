#!/usr/bin/env python3
"""Download a task's published validation split from the Hub into data/<task>/val-*.parquet (2026-09-30).

prep.py only fetched train/test for Hub sources, so split.py carved val as a random 10% of train; for tasks whose
official test is held out by group (slides, labels, hands, patients) that val shares groups with train and
overestimates test accuracy. This writes the published validation split with exactly prep.py's processing
(same revision, image column, label field, keep/shrink rule), for revalsplit.py to use as val.
Usage: fetch_official_val.py <task> <hub split name>
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep  # noqa: E402
from spec import S  # noqa: E402


def main(task, hub_split, repo=None, limit=None, out_split="val"):
    """repo: another Hub dataset holding the same data with a validation split (e.g. dpdl-benchmark/dmlab, the
    TFDS dmlab 2.0.1 splits, for the webdataset-sourced dmlab); limit/out_split: for consistency checks only."""
    import datasets
    from datasets import Image as HFImage

    sp, d = dict(S[task]), prep.OUT / task
    if repo:
        sp = {"hf": repo, "keep": sp.get("keep")}
    assert prep.REV.get(sp["hf"]), f"v3: {sp['hf']} has no pinned revision in {prep.HERE.parent / 'revisions.json'}"
    assert not sp.get("wds_files") and not sp.get("kind"), "only plain Hub sources are handled here"
    assert out_split != "val" or not list(d.glob("val-*.parquet")), f"{d} already has val shards"
    meta = json.loads((d / "meta.json").read_text())
    str_labels = {k: v for k, v in meta.get("label_strings", {}).items()}
    t0 = time.time()
    ds = datasets.load_dataset(sp["hf"], sp.get("config"), split=hub_split, streaming=True, revision=prep.REV.get(sp["hf"]))
    feats = ds.features or {}
    img_col = next((k for k, v in feats.items() if isinstance(v, HFImage)), None) or next(k for k in feats if k.lower() in prep.IMG_EXT)
    if isinstance(feats.get(img_col), HFImage):
        ds = ds.cast_column(img_col, HFImage(decode=False))
    lab = sp.get("label") or next(k for k in ("label", "labels", "cls") if k in feats)
    w, n, skipped = prep.Writer(d, out_split), 0, []
    for i, ex in enumerate(ds):
        y = ex[lab]
        if isinstance(y, str):
            y = int(y) if y.strip().isdigit() else str_labels[y]      # unseen string label -> KeyError (fail loudly)
        try:
            raw = prep.shrink(prep.image_bytes(ex[img_col]), sp.get("keep"))
        except (OSError, ValueError):
            skipped.append(i)
            continue
        w.add(raw, int(y))
        n += 1
        if limit and n >= limit:
            break
    w.close()
    if out_split == "val":   # v3 copy: data/<task>/meta.json is never rewritten; the record goes to <root>/fetch_meta/
        rec = {"task": task, "hub_repo": sp["hf"], "revision": prep.REV.get(sp["hf"]), "hub_split": hub_split, "rows": n,
               "skipped_unreadable": skipped, "seconds": round(time.time() - t0), "added": "2026-09-30 fetch_official_val.py (v3 copy)"}
        (HERE.parent / "fetch_meta" / f"{task}.official_val.json").write_text(json.dumps(rec, indent=1))
    print(task, sp["hf"], hub_split, n, "rows", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], repo=a[2] if len(a) > 2 else None, limit=int(a[3]) if len(a) > 3 else None,
         out_split=a[4] if len(a) > 4 else "val")
