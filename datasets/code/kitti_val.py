#!/usr/bin/env python3
"""Official (video-disjoint) validation split for kitti_distance -> data/kitti_distance/val-*.parquet (2026-09-30).

The package's source (clip-benchmark/wds_vtab-kitti_closest_vehicle_distance) has only TFDS kitti's train and test;
TFDS kitti 3.3.0 splits by video ("images from the same video do not traverse the splits"). dpdl-benchmark/kitti
mirrors TFDS kitti with its 423-image validation split and the object annotations. Labels are recomputed with
VTAB's rule (task_adaptation/data/kitti.py, _closest_vehicle_distance_pp): vehicles = type < 3 (Car, Van, Truck),
dist = min z of their locations (1000 when none), label = max{i : thrs[i] < dist}, thrs = [-100, 8, 20, 999].
Checks first that the mirror's test split matches the package's test (dHash + label) and that the recomputed label
equals the mirror's label_distance. Images get prep.py's processing for this task (short side > 256 -> 256, JPEG 95).
Usage: kitti_val.py
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep  # noqa: E402
from split import dhash_img  # noqa: E402

TASK, REPO = "kitti_distance", "dpdl-benchmark/kitti"
THRS = np.array([-100.0, 8.0, 20.0, 999.0])


def vtab_label(objects):
    z = [loc[2] for typ, loc in zip(objects["type"], objects["location"]) if typ < 3] + [1000.0]
    return int(np.max(np.flatnonzero(THRS - min(z) < 0)))


def stream(split):
    import datasets
    from datasets import Image as HFImage
    return datasets.load_dataset(REPO, split=split, streaming=True, revision=prep.REV[REPO]).cast_column("image", HFImage(decode=False))  # v3: pinned


def main():
    d = prep.OUT / TASK
    assert not list(d.glob("val-*.parquet"))
    # 1) the mirror's test == the package's test (same images, same labels under our label rule)
    pk = {}
    for f in sorted(d.glob("test-*.parquet")):
        t = pq.read_table(f)
        for b, y in zip(t.column("image").to_pylist(), t.column("label").to_pylist()):
            pk.setdefault(dhash_img(Image.open(io.BytesIO(b))), set()).add(y)
    keys = np.array(list(pk), dtype=np.uint64)
    n = found = agree = mirror_agree = 0
    for ex in stream("test"):
        y = vtab_label(ex["objects"])
        mirror_agree += y == ex["label_distance"]
        h = np.uint64(dhash_img(Image.open(io.BytesIO(prep.image_bytes(ex["image"])))))
        n += 1
        dist = np.array([bin(int(x)).count("1") for x in (keys ^ h)])   # the package re-encoded at 256 px -> a few bits differ
        j = int(dist.argmin())
        if dist[j] <= 6:
            found += 1
            agree += y in pk[int(keys[j])]
    check = {"mirror_test_rows": n, "found_in_package_test_by_dhash_hamming_le6": found, "label_agrees": agree,
             "vtab_label_eq_label_distance": mirror_agree}
    print("test check", check, flush=True)
    assert found >= 0.95 * n and agree >= 0.99 * found, check
    # 2) the validation split
    w, m, eq, t0 = prep.Writer(d, "val"), 0, 0, time.time()
    for ex in stream("validation"):
        y = vtab_label(ex["objects"])
        eq += y == ex["label_distance"]
        w.add(prep.shrink(prep.image_bytes(ex["image"]), False), y)
        m += 1
    w.close()
    rec = {"task": TASK, "hub_repo": REPO, "revision": prep.REV[REPO], "hub_split": "validation", "rows": m,  # v3 copy: meta.json untouched
           "label_rule": "VTAB closest_vehicle_distance", "vtab_label_eq_label_distance": eq, "test_consistency_check": check,
           "seconds": round(time.time() - t0), "added": "2026-09-30 kitti_val.py (v3 copy)"}
    (HERE.parent / "fetch_meta" / f"{TASK}.official_val.json").write_text(json.dumps(rec, indent=1))
    print("validation rows", m, "label==label_distance", eq)


if __name__ == "__main__":
    main()
