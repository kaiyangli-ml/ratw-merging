#!/usr/bin/env python3
"""Re-split tasks whose published splits are unusable (2026-09-29), in place under data/<task>/.

  mit_indoor67, pokemon : Roboflow exports whose train/valid/test are not stratified (valid holds classes 0-20
                          only, test classes 14-66) -> pool all three, then 80/20 by a fixed per-image hash.
  human_action          : the published test split has no labels (all 0) -> use the train split only, 80/20.
The old shards are moved to data/<task>/published/ (kept); meta.json records the change; split.py then carves
val as a stratified 10% of the new train. Test membership: sha1(image bytes) -> 20% (same rule as prep.py's
single-split sets, keyed by content so a duplicate image always lands on one side).
"""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
POOL = {"mit_indoor67": ("train", "val", "test"), "pokemon": ("train", "val", "test"), "human_action": ("train",)}
SCHEMA = pa.schema([("image", pa.binary()), ("label", pa.int32())])


def main(task):
    d = ROOT / "data" / task
    meta = json.loads((d / "meta.json").read_text())
    pub = d / "published"
    pub.mkdir(exist_ok=True)
    for f in d.glob("*.parquet"):
        f.rename(pub / f.name)
    rows = {"train": [], "test": []}
    seen = set()
    for s in POOL[task]:
        for f in sorted(pub.glob(f"{s}-*.parquet")):
            t = pq.read_table(f)
            for img, lab in zip(t.column("image").to_pylist(), t.column("label").to_pylist()):
                h = hashlib.sha1(img).hexdigest()
                if h in seen:                   # identical image listed twice: keep one copy
                    continue
                seen.add(h)
                rows["test" if int(h[:8], 16) % 100 < 20 else "train"].append((img, lab))
    for s, rs in rows.items():
        for part in range(0, len(rs), 20_000):
            chunk = rs[part:part + 20_000]
            pq.write_table(pa.table({"image": [x for x, _ in chunk], "label": [y for _, y in chunk]}, schema=SCHEMA),
                           d / f"{s}-{part // 20_000:05d}.parquet")
    meta["resplit"] = {"reason": {"mit_indoor67": "Roboflow splits not stratified", "pokemon": "Roboflow splits not stratified",
                                  "human_action": "published test split unlabeled"}[task],
                       "pooled_from": list(POOL[task]), "rule": "sha1(image) % 100 < 20 -> test; old shards in published/"}
    meta["counts"] = {s: len(rs) for s, rs in rows.items()}
    meta["self_split"] = True
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(task, meta["counts"])


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
