# The CLIPMerge-100 tasks: data contract

This folder is the data side of the CLIPMerge-100 benchmark; the benchmark itself is described in the top-level `README.md`.

We do not redistribute images. This folder contains the code that downloads every dataset from its public source at a
pinned revision, the exact train / val / test indices we used (`splits/`), the zero-shot heads (`classes/`,
`classes_fb/`) and the script that trained the experts (`code/train_clip.py`).
`DATASETS.md` (and `datasets.csv`) lists each task with its source, pinned revision, license as stated on the source page,
number of classes, split sizes and the validation rule.

## Download (about 127 GB after conversion)

```bash
pip install -r ../requirements.txt                    # pinned pillow / pyarrow / datasets matter for byte-identical images
export HF_TOKEN=hf_...                                 # recommended: anonymous downloads are rate limited (HTTP 429)
export HF_DATASETS_CACHE=/large/disk/hf_cache         # optional: the Hugging Face cache also needs space
ln -s /large/disk/clipmerge100_images data                     # optional: images are written to datasets/data/<task>/
bash code/run_prep.sh                                 # all 100 tasks; finished tasks are skipped
bash code/run_prep.sh mnist dtd                       # or only some tasks
```

- 92 datasets come from the Hugging Face Hub (no gated dataset, no login needed), the eight MedMNIST+ tasks from Zenodo
  record 10519652 (the official 224-pixel `.npz` files) and cassava from the iCassava 2019 archive.
- The 20 FusionBench tasks keep the original image bytes. For the other tasks, images whose short side exceeds 256 pixels
  are resized to 256 and re-encoded as JPEG (quality 95).
- The six DomainNet tasks are written in one pass when requested together.
- `run_prep.sh` also re-splits the three tasks whose published splits cannot be used (`code/resplit_local.py`, see below).
- It also fetches the published, group-held-out validation splits of pcam, dmlab, kitti_distance, eeg_seizure_spectrogram
  and person_presence (`code/fetch_official_val.py`, `code/kitti_val.py`); without them `verify` fails for these five tasks.

## Splits: use the shipped indices and verify them

`splits/<task>/{train,val,test}.npy` are the splits used to train and evaluate the experts; each row is
(shard id, row in shard) into `data/<task>/` (for MedMNIST the row is the array index). Do not re-split. After the
download, check that the indices address the same images and labels as ours:

```bash
python code/splits_tool.py verify $(cat code/tasks_all100.txt)    # every split must report "identical"; exit code 1 otherwise
```

`verify` recomputes, from your local files, a SHA-256 digest over the per-image fingerprints (first 8 bytes of the SHA-1 of
the stored image bytes, or of the pixel array for MedMNIST, plus the label) and compares it with `fingerprint.json`.
A single wrong or reordered image makes it fail. If it fails because the upstream data changed or a different Pillow
version re-encoded images differently, re-download with the versions in `requirements.txt`.
If a task fails with "rows not addressable" or a digest mismatch, check `data/<task>/meta.json` for `skipped_unreadable`:
`prep.py` skips rows it cannot read (a few files in waste_sorting are genuinely unreadable), network errors while streaming
(HTTP 429 rate limits, server errors, timeouts) are retried up to five times and then stop the task, because they would silently drop rows; set
`HF_TOKEN` or run fewer tasks in parallel and rerun. For a task prepared with an older copy of this script, delete
`data/<task>/` and run `bash code/run_prep.sh <task>` again.

### How the splits were made (`code/split.py`, `code/resplit_local.py`, `code/smallnorb_groupsplit.py`)

1. **Test.** The official test split for 86 tasks. For ten tasks (whu_rs19, rsscn7, patternnet, uc_merced, wikiart_style,
   colorectal_histology, malaria_cells, mit_indoor67, pokemon, human_action) a fixed hash-based 20% sample of a published
   split (SHA-256 of label and sample key, or SHA-1 of the image content for the three re-split tasks). For food101,
   tomato_leaf, fairface_age and chess_pieces, the published validation split is used for testing.
2. **Validation.** For 81 tasks, a stratified 10% holdout of the training split (seed 0; a class with one training image
   keeps it in train). For 17 tasks, a published validation split (e.g. pcam, kitti_distance, dmlab,
   eeg_seizure_spectrogram, person_presence, where random splitting could put images of the same source in validation and
   test). The two smallNORB tasks are split by object instance: instances 4, 6, 7, 8 for training, 9 for validation and
   0, 1, 2, 3, 5 for testing (`code/smallnorb_groupsplit.py` recovers the instance from TFDS `smallnorb` 2.0.0; only needed
   to regenerate the shipped indices).
3. **Exact duplicates** (same image bytes, or same pixels for MedMNIST) are removed from train and val when they also occur
   in test, and from train when they also occur in val. Near-duplicates (64-bit dHash distance <= 2) are counted in
   `report.json` but not removed. The three splits are disjoint.

Validation images are used only for selection and for the recovery scores of RaTW: at most 1,000 images per task (a fixed sample, seed 0). Test images are never used to choose anything.

## Heads

- 20 FusionBench tasks: `classes_fb/<task>.json`, class names and templates exported verbatim from FusionBench.
- 80 other tasks: `classes/<task>.json` (`code/classes.py`). Where the stored labels are not 0..C-1, `label_values` maps them.
- A class embedding is the text embedding of every template, each L2-normalised, averaged and renormalised;
  logits = logit_scale.exp() * normalised image embedding @ head^T.

## Training the experts (not needed to reproduce the merging results)

`code/train_clip.py` fine-tunes the CLIP vision encoder on one task with the FusionBench recipe (Adam, lr 1e-5,
weight decay 0, cosine schedule, 4,000 steps, batch 128, seed 42, fp32, no augmentation; text tower frozen):

```bash
MODEL=openai/clip-vit-base-patch32 bash code/run_train.sh mnist      # writes ckpts/clip-vit-base-patch32/mnist/
```
