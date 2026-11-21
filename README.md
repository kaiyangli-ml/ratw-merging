# RaTW: Recovery-aware Task Weighting

Code, the **CLIPMerge-100** benchmark and the expert checkpoints for *Large-scale Model Merging via Recovery-aware Task
Weighting* (anonymous CVPR 2027 submission).

<p align="center"><img src="docs/fig2_overview.png" width="100%" alt="Overview of RaTW and ReForge++"></p>

When many experts are merged into one model, a few tasks lose most of what their expert learned, and this tail grows with
the number of tasks. **RaTW** measures, per task, the validation samples that the expert gets right but the merged model
gets wrong, and re-merges the experts with larger weights on the tasks that lost the most. It plugs into ten existing
merging methods. **ReForge++** repeats this inside ReForge for several rounds.

## CLIPMerge-100

A benchmark for merging at scale: **100 image-classification tasks, 200 fine-tuned CLIP experts**, with fixed splits and
metrics, so that a merging method can be compared at T = 20, 50 and 100 tasks.

| | |
|---|---|
| Tasks | 100 public datasets (`TASKS_100.csv`): objects, scenes, remote sensing, medical, digits, textures, synthetic, art, food, plants, faces, spectrograms |
| Task sets | nested: the first 20 are FusionBench's TALL-20; 50 and 100 add tasks in the order of `TASKS_100.csv` |
| Backbones | CLIP ViT-B/32 and ViT-L/14, one fully fine-tuned vision encoder per task |
| Splits | exact train / validation / test indices in `datasets/splits/`, checked against your download by `splits_tool.py verify` |
| Metrics | **Mean** test accuracy and **tail20**: mean retention (merged accuracy / expert accuracy) on the 20% worst-retained tasks |

### Expert checkpoints

All 200 experts used in the paper are on the Hugging Face Hub (anonymous account, pinned revisions):

| Backbone | Repository | Revision | Size |
|---|---|---|---|
| ViT-B/32 (100 experts) | [jhnb45C/clip-vit-b32-100tasks](https://huggingface.co/jhnb45C/clip-vit-b32-100tasks) | `c2f5437` | 35.0 GB |
| ViT-L/14 (100 experts) | [jhnb45C/clip-vit-l14-100tasks](https://huggingface.co/jhnb45C/clip-vit-l14-100tasks) | `803f5aa` | 121.3 GB |

```bash
bash scripts/download_experts.sh l14              # all 100 ViT-L/14 experts into experts/clip-vit-l14-100tasks/
bash scripts/download_experts.sh b32 mnist dtd    # or only some tasks
```

Each expert is `<task>/vision_model/` (Hugging Face `CLIPVisionModel`, fp32 safetensors). Point `expert_checkpoint_root`
in the config at the downloaded folder.

## What is here

| | |
|---|---|
| `ratw/` | RaTW for Task Arithmetic, Fisher, TIES, TSV-M, ISO-CTS, RegMean, RegMean++, LOT, WUDI and ACE-Merging |
| `reforge/` | ReForge and ReForge++ |
| `datasets/`, `TASKS_100.csv` | CLIPMerge-100: download code, split indices, zero-shot heads, expert training script |
| `scripts/download_experts.sh` | expert download |

## Quick start

```bash
conda env create -f environment.yml && conda activate ratw
cd ratw && python run.py verify && python -m unittest discover -s tests && cd ..   # no GPU or data needed

cd datasets && bash code/run_prep.sh && python code/splits_tool.py verify $(cat code/tasks_all100.txt) && cd ..
bash scripts/download_experts.sh l14
```

Then set `dataset_root`, `expert_checkpoint_root` and `output_root` in a copy of `ratw/config.vitl14.example.json` and run
one method at one task count:

```bash
python ratw/run.py init    --config my_config.json
python ratw/run.py experts --config my_config.json
python ratw/run.py native  --config my_config.json --method task_arithmetic --n 20
for g in 0.25 0.5 1 2 3; do python ratw/run.py gamma --config my_config.json --method task_arithmetic --n 20 --gamma $g; done
python ratw/run.py final   --config my_config.json --method task_arithmetic --n 20
python ratw/run.py collect --config my_config.json      # writes RESULTS.md
```

Tested with Python 3.11, PyTorch 2.7.1 and CUDA 12.6.

## More

- [docs/BENCHMARK.md](docs/BENCHMARK.md): CLIPMerge-100 in detail: tasks, splits and metrics
- [docs/DETAILS.md](docs/DETAILS.md): the search protocol, candidate counts, ReForge++, repository layout and outputs

Code: MIT (`LICENSE`); the vendored FusionBench keeps its own license. Datasets keep their original licenses (`datasets/DATASETS.md`).
