# The CLIPMerge-100 benchmark

Existing model-merging benchmarks stop at 8, 14 or 20 image-classification tasks. At that size the average accuracy of a
merged model hides how much individual experts lose, and the number of tasks is too small to see how merging degrades as
T grows. CLIPMerge-100 extends the standard FusionBench task lists to 100 tasks, on two CLIP backbones, with the experts,
the splits and the metrics fixed, so that the same merging method can be compared at T = 8, 14, 20, 50 and 100.

## What is in it

| Item | Definition |
|---|---|
| Tasks | 100 image-classification tasks from public sources (`TASKS_100.csv`, `datasets/DATASETS.md`): natural and fine-grained objects, scenes, remote sensing, medical imaging (including the MedMNIST+ tasks), digits and symbols, textures, synthetic geometry and counting tasks (CLEVR, dSprites, smallNORB, DMLab, KITTI), art, food, plants and insects, gestures, faces, spectrograms. Between 2 (`bangla_vs_assamese_script`) and 525 (`birds525`) classes. |
| Nested task sets | T in {8, 14, 20, 50, 100}. The first 20 tasks are the TALL-20 tasks of FusionBench in FusionBench's order; the first 8 and the first 14 tasks are the FusionBench 8- and 14-task sets; tasks 21-50 and 51-100 are added in the order of `TASKS_100.csv` (column `smallest_set` gives the smallest set that contains a task). A larger set always contains the smaller ones. |
| Backbones | CLIP ViT-B/32 and ViT-L/14 (OpenAI weights, 224-pixel inputs). |
| Experts | One fully fine-tuned vision encoder per task and backbone, 200 in total. Adam, learning rate 1e-5, no weight decay, 4,000-step cosine schedule, batch size 128, seed 42 (`datasets/code/train_clip.py`). For both backbones only the vision encoder is trained, without augmentation; the text encoder, projection and logit scale are frozen. The 20 ViT-B/32 FusionBench experts were retrained so that none of them has seen our validation images. |
| Heads | Every task has a frozen zero-shot classification head built from the task's class names and prompt templates (`datasets/classes/`; the 20 FusionBench tasks use FusionBench's own names and templates, `datasets/classes_fb/`). Experts and merged models share these heads, so merging only changes the vision encoder. |
| Size | 4,147,530 training, 504,446 validation and 1,103,276 test images, 5.76 million in all. A test set has 128 to 73,728 images (median about 5,000). |
| Reference points | The paper reports, for ViT-L/14, a zero-shot mean accuracy of 65.61 / 53.20 / 48.11 % and an individual-expert average of 93.70 / 92.18 / 89.79 % at T = 20 / 50 / 100: the gap that a merged model has to close grows with T. Expert test accuracies per task are in `TASKS_100.csv`; they range from 27.6 % (`smallnorb_azimuth`) to 100 % on ViT-L/14. |

## What is measured

All numbers are computed per task on the test split and averaged over the tasks of the set with equal weight.

* **Mean** is the mean test accuracy over the T tasks.
* **Retention** of task t is `100 * accuracy(merged model, t) / accuracy(expert t, t)`, so that a task on which even the
  expert is weak is not penalized for it.
* **tail20** is the mean retention over the `ceil(0.2 T)` tasks with the lowest retention. The tasks are re-sorted for
  every model, so two methods are compared on their own worst tasks; the same definition is implemented in
  `ratw/protocol.py` (`metrics`). tail20 is a reporting metric and is never used for selection.
* A merged model is **selected on validation only**: for every candidate, the mean validation accuracy with equal weight
  per task, on a fixed subset of at most 1,000 validation images per task (seed 0; 59 tasks have 1,000 or more validation
  images, the smallest subset has 70). Test images never choose a hyperparameter. Ties are broken toward the smaller gamma and
  then by the canonical JSON of the method's parameters (`resources/protocols/native_search_grids.json`).
* The recovery scores `beta_t` use the same validation subset. The data-assisted ReForge variant (DA-stat) additionally uses
  128 training images per task (seed 0) to collect activation statistics.

## How the splits were made

Full details, with the code that makes them, are in `datasets/README.md`; in short:

* **Test.** The published test split for 86 tasks. For ten tasks whose published splits are not usable (a single published
  split, or unstratified or unlabeled test data) a fixed 80/20 split by a hash of (label, key) for seven of them and by the
  image hash for `mit_indoor67`, `pokemon` and `human_action`. For four tasks (`food101`, `tomato_leaf`, `fairface_age`,
  `chess_pieces`) the published validation split is used as the test split.
* **Validation.** A stratified 10 % of the training split (seed 0) for 81 tasks; the published validation split for 17 tasks,
  chosen where a random split could put images of the same slide, video or session in validation and test (`pcam`,
  `kitti_distance`, `dmlab`, `eeg_seizure_spectrogram`, `person_presence`, ...); and for the two smallNORB tasks the toy
  instance 9 of every category (training uses instances 4, 6, 7 and 8, test uses 0, 1, 2, 3 and 5).
* **Duplicates.** Exact duplicates (the SHA-1 of the stored image bytes, or of the pixel array for MedMNIST) are removed
  within each task: an image found in test is removed from training and validation, and one found in validation is removed
  from training. Near duplicates (64-bit dHash distance up to 2) are counted, not removed (`TASKS_100.csv`, column
  `near_dup_share_pct`; the number is a similarity flag, high for tiny synthetic images such as dSprites and MNIST).
* **Splits are shipped, not regenerated.** `datasets/splits/<task>/{train,val,test}.npy` hold the exact indices, and
  `python datasets/code/splits_tool.py verify ...` checks, with a hash over per-image fingerprints, that the images you
  downloaded are the ones we used. `resources/protocols/task_split_manifest.csv` records, per task, the split rule, the
  source shards, the split sizes, the checksums of the split files and the removed duplicates.

## What the benchmark does not guarantee

We state these limits because they decide how the numbers can be read.

* **Grouping is verified only for smallNORB**, whose toy-instance IDs were recovered by exact pixel matching for all
  24,300 source training images. The reports of the published PCam and KITTI splits describe them as slide- and video-disjoint,
  but we do not store their group IDs, and patient grouping of `eeg_seizure_spectrogram` is undocumented. For all other
  tasks no subject, patient, video or object grouping is imposed or checked, so validation or test images of medical,
  face and gesture tasks may share subjects with training images.
* **Related sources overlap.** Some tasks come from related collections (for example `caltech101` and `caltech256`,
  `plantvillage` and `tomato_leaf`, `cub200` and `birds525`; `stanford_dogs`, `imagewoof` and `tiny_imagenet` are all drawn
  from ImageNet), so one task's test images can appear in another expert's training data. A cross-task check over all 5.76 M
  images (exact duplicates and dHash distance up to 2, with a thumbnail verification) matched about 11,000 test images to
  another task's training or validation split. Eight tasks have more than 5 % of their test images matched
  (`tomato_leaf`, `plantvillage`, `caltech101`, `mit_indoor67`, `bangla_vs_assamese_script`, `imagewoof`, `sun397`,
  `stanford_dogs`); all others have about 1 % or less. The matches are algorithmic and were not verified by hand. In the paper,
  excluding these eight tasks from evaluation (with their experts still merged) changes the average gain of RaTW per
  backbone and task count by at most 0.2 points in Mean and 0.3 points in tail20.
* **Tasks differ a lot in difficulty and size.** Training sets range from 545 to 525,191 images and validation subsets from
  70 to 1,000. The floor in `beta_t = max(k_t, 1) / |C_t|` depends on the validation-set size, which is why recovery scores of
  the smallest validation sets are noisier (the paper quantifies it in the appendix).
* **The expert checkpoints are not in this package.** They are too large (about 160 GB for the 200 experts: 35 GB for ViT-B/32 and 121 GB for ViT-L/14); they will be
  released after the review period.

## Files of the benchmark

| Path | Contents |
|---|---|
| `TASKS_100.csv` | the 100 tasks in benchmark order: smallest nested set, source, pinned revision, license, number of classes, split sizes, test and validation rule, exact duplicates removed (train-test / train-val / val-test), near-duplicate share, validation-subset size, expert test accuracy (ViT-L/14 and ViT-B/32) |
| `datasets/` | download and conversion code (`code/run_prep.sh`), exact split indices (`splits/`), zero-shot heads (`classes/`, `classes_fb/`), the script that trained the experts (`code/train_clip.py`), pinned dataset revisions (`revisions.json`, `datasets.csv`), licenses (`DATASETS.md`) |
| `resources/protocols/` | the ordered Native search grids (`native_search_grids.json`) and the per-task split manifest (`task_split_manifest.csv`) |

We do not redistribute images. Every dataset is downloaded from its public source at the pinned revision.
