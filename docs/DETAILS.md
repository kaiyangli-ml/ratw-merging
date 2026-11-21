# Protocol, ReForge++ and repository reference

## Running RaTW, stage by stage

`bash ratw/run_all.sh /absolute/path/my_config.json` runs every method and task count sequentially; `ratw/slurm_example.sh`
is a scheduler template. The protocol of each stage:

1. Search the **entire original parameter grid** of the method (`ratw/configs/grids.json`, listed in
   `resources/protocols/native_search_grids.json`) on the validation subset; select by mean validation accuracy. This is
   the Native model.
2. Freeze the Native model as the reference R. Compute `beta_t`, keeping the paired correctness bits.
3. For every gamma in {0.25, 0.5, 1, 2, 3} search the **same complete grid** with the weights `q_t`; the reference and `beta`
   stay fixed. Gamma = 0 reuses the Native model.
4. Pick the overall model by validation mean (ties: smaller gamma, then canonical parameter order); replay the saved model on
   validation (must agree within 0.05 points) and test the Native and the +RaTW model.
5. Report Mean and tail20 (retention re-sorted for each model).

| Method | Native candidates | Candidates with RaTW (6 gamma values x grid) |
|---|---:|---:|
| Task Arithmetic | 13 | 78 |
| Fisher | 10 | 60 |
| TIES | 71 | 426 |
| TSV-M | 15 | 90 |
| ISO-CTS | 57 | 342 |
| RegMean | 28 | 168 |
| RegMean++ | 18 | 108 |
| LOT | 10 | 60 |
| WUDI | 8 | 48 |
| ACE-Merging | 216 | 1,296 |

The candidate counts are numbers of configurations, not measured cost. Memory needs grow with T: one hundred fp32 ViT-L/14
experts alone take about 120 GB of host memory, and some Native checks need several hundred GB.

## ReForge and ReForge++

In `reforge/`. The scripts read their paths from environment variables documented at the top of
`reforge/config.py` (`BACKBONE`, `MB_DATA_ROOT`, `MB_CKPT_ROOT`, `MB_WORK`, `MB_RUNS`, ...). With the data contract of this
repository, set `MB_DATA_ROOT` to `datasets/`. `reforge/pipeline.py` builds the baselines and the ReForge chains as one job
graph; `reforge/reforge_pp.py` has the single steps (`anchor`, `score`, `refine`). `reforge/examples/reforge_pp_rounds.sh`
shows the ReForge++ rounds as we ran them: measure `beta` at the previous round's model (`measure_pp.py`), then a 200-trial
Bayesian optimization of the scales (in [0, 2]), the ridge strengths (in [1e-4, 1e2]) and gamma (in [0, 3] on ViT-B/32 and
[0, 2] on ViT-L/14) (`reforge_pp.py refine ... --inner bsum --search-gamma ...`), three rounds.

## Repository layout

| Path | Contents |
|---|---|
| `ratw/run.py`, `ratw/backend.py`, `ratw/protocol.py` | the staged runner (plan, doctor, init, experts, native, gamma, final, collect), the method dispatch and the pure protocol functions (grid selection, Mean and tail20) |
| `ratw/runtime/` | RaTW weighting adapters of the ten methods (`adapters.py`, `algorithms.py`, `fisher_adapter.py`, `wudi_optimizer.py`, `lowmem_rpp.py`), CLIP heads, validation cache and the FusionBench test evaluator (`reforge_fb.py`, `ds100_fb.py`) |
| `ratw/configs/` | the Native grids (`grids.json`), task sets and name aliases |
| `ratw/vendor/` | FusionBench 0.2.33 with the local fixes used in the experiments, with its license |
| `ratw/tests/` | unit tests (no GPU, no data) |
| `reforge/` | ReForge / ReForge++ (`reforge_pp.py`, `reforge_core.py`, `inner_solvers.py`, `measure_pp.py`), the job graph (`pipeline.py`) and the baselines (`baselines_jobs.py`, `merge_job.py`, `extra_baselines.py`), task sets and grids |
| `datasets/`, `resources/`, `TASKS_100.csv` | the benchmark ([BENCHMARK.md](BENCHMARK.md)) |

`ratw/runtime/doge_*.py` and the `doge` entry of the grids belong to a method that is not part of the paper's results; it is
kept for completeness and excluded from the ten methods above.

## Outputs of `ratw/run.py`

```
<output_root>/<method>_<n>/
  native_grid/{trials.json,best.pt,best.json,DONE.json}     Native search
  reference.pt  beta.json  calibration_identity.json        reference model and recovery scores
  gamma_<gamma>/{trials.json,best.pt,best.json,DONE.json}   search with weights, one directory per gamma
  validation_selection.json  validation_candidates.json     selection on validation
  native/  rw/                                              {replay.json, report.json, DONE.json}: test of the two selected models
  pair.json                                                 Native versus +RaTW
<output_root>/{RESULTS.md,results.json}
```

A restarted stage skips exactly the finished parameter identities; checkpoints and JSON files are replaced atomically.

## What this package does not contain

* The vision-language experiments of the paper (InternVL2.5-1B and Qwen2-VL-7B with LoRA experts).
* The images (download them with `datasets/code/run_prep.sh`). The expert checkpoints are on the Hugging Face Hub (see the README).
* Logs and raw outputs of our runs.
* A re-run of `reforge/` outside our environment: its scripts and tests were copied from the working pipeline with the
  cluster-specific launchers removed. `reforge/tests/toy_e2e.py` runs the whole job graph on a tiny randomly initialized CLIP
  on the CPU, but it needs the CLIP tokenizer from the Hugging Face cache. We ran it on this package copy (Python 3.11,
  torch 2.7.1, transformers 4.55.4, Optuna 4.8.0, CPU only): 116 of 116 checks passed in about 69 minutes. It checks that the
  job graph, round chaining and file contracts are consistent; it does not check accuracy numbers. A re-run of the paper's
  ReForge results on the real checkpoints and data was not done outside our environment.
