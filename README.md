# RaTW: Recovery-aware Task Weighting

Code and benchmark for *Large-scale Model Merging via Recovery-aware Task Weighting* (anonymous CVPR 2027 submission).

<p align="center"><img src="docs/fig2_overview.png" width="100%" alt="Overview of RaTW and ReForge++"></p>

When many experts are merged into one model, a few tasks lose most of what their expert learned, and this tail grows with
the number of tasks. **RaTW** measures, per task, the validation samples that the expert gets right but the merged model
gets wrong, and re-merges the experts with larger weights on the tasks that lost the most. It plugs into ten existing
merging methods. **ReForge++** repeats this inside ReForge for several rounds.

## What is here

| | |
|---|---|
| `ratw/` | RaTW for Task Arithmetic, Fisher, TIES, TSV-M, ISO-CTS, RegMean, RegMean++, LOT, WUDI and ACE-Merging |
| `reforge/` | ReForge and ReForge++ |
| `datasets/`, `TASKS_100.csv` | **CLIPMerge-100**: 100 image-classification tasks with fixed splits, nested sets of 20, 50 and 100 tasks, on CLIP ViT-B/32 and ViT-L/14 |

## Quick start

```bash
conda env create -f environment.yml && conda activate ratw
cd ratw && python run.py verify && python -m unittest discover -s tests && cd ..   # no GPU or data needed

cd datasets && bash code/run_prep.sh && python code/splits_tool.py verify $(cat code/tasks_all100.txt) && cd ..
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

Experts go at `<expert_root>/<task>/vision_model/` (Hugging Face `CLIPVisionModel`). The 200 expert checkpoints (about
160 GB) are not included and will be released after the review period. Tested with Python 3.11, PyTorch 2.7.1 and CUDA 12.6.

## More

- [docs/BENCHMARK.md](docs/BENCHMARK.md): tasks, splits, metrics (Mean, tail20) and the known limits of CLIPMerge-100
- [docs/DETAILS.md](docs/DETAILS.md): the search protocol, candidate counts, ReForge++, repository layout and outputs

Code: MIT (`LICENSE`); the vendored FusionBench keeps its own license. Datasets keep their original licenses (`datasets/DATASETS.md`).
