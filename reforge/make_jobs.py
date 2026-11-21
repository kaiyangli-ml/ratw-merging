#!/usr/bin/env python3
"""Write the job list (jobs.jsonl) of the merging benchmark: RegMean Gram jobs, merge jobs, and val grid-search jobs.
Job order = priority (grams and merges unlock evaluations; 100-task merges first because they take longest).
Usage: make_jobs.py
"""
import json

import numpy as np

from common import WORK, all_tasks, settings

r = lambda a, b, s: [round(x, 4) for x in np.arange(a, b + 1e-9, s)]
GRID = {
    "ta": r(0.01, 0.10, 0.01) + r(0.12, 0.40, 0.02) + r(0.45, 1.0, 0.05),                       # 37
    "ties_sum": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
    "ties_mean": r(0.3, 3.0, 0.15),                                                             # 19
    "iso": r(0.3, 3.0, 0.1),                                                                    # 28
}
TIES_K = [5, 10, 20, 30, 50, 70, 100]
ISO_FRAC = [0.5, 0.6, 0.7, 0.8, 0.9]
WUDI_LR = [5e-6, 1e-5, 2e-5]
WUDI_IT = [50, 100, 200, 300, 400, 500, 600, 800]
REG_ALPHA = r(0.0, 1.0, 0.05)                                                                   # 21


def main():
    jobs = [{"id": f"grams_{t}", "kind": "grams", "task": t} for t in all_tasks()]
    merges, evals = [], []
    for s in ["100", "50", "20"]:
        m = [("ta", {}, ["sum"], "ta"), ("iso_c", {}, ["default"], "iso")]
        m += [("ties", {"k": k, "merge_func": f}, [f"k{k}_{f}"], f"ties_{f}") for k in TIES_K for f in ("sum", "mean")]
        m += [("iso_cts", {"frac": f}, [f"frac{f}"], "iso") for f in ISO_FRAC]
        m += [("wudi", {"lr": lr, "iters": WUDI_IT}, [f"lr{lr:g}_it{n}" for n in WUDI_IT], None) for lr in WUDI_LR]
        m += [("regmean", {"alphas": REG_ALPHA}, [f"alpha{a:g}" for a in REG_ALPHA], None)]
        for meth, params, tags, grid in m:
            mid = f"merge_{s}_{meth}_" + "_".join(f"{k}{v}" for k, v in params.items() if k not in ("iters", "alphas")) if params else f"merge_{s}_{meth}"
            merges.append({"id": mid, "kind": "merge", "setting": s, "method": meth, "params": params, "outputs": tags})
            lams = GRID[grid] if grid else [1.0]
            for tag in tags:
                evals.append({"id": f"val_{s}_{meth}_{tag}", "kind": "eval", "setting": s, "method": meth, "tag": tag,
                              "lambdas": lams, "split": "val", "after": mid})
    # slow merges first inside the merge block
    slow = lambda j: {"wudi": 0, "iso_cts": 1, "regmean": 2, "ties": 3}.get(j["method"], 4)
    merges.sort(key=lambda j: (slow(j), -int(j["setting"])))
    jobs += merges + evals
    (WORK / "jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs) + "\n")
    n_eval = sum(len(j["lambdas"]) for j in evals)
    print(len(jobs), "jobs:", sum(j["kind"] == "grams" for j in jobs), "grams,", len(merges), "merges,", len(evals),
          "eval jobs =", n_eval, "evaluations;", {s: len(v) for s, v in settings().items()})


if __name__ == "__main__":
    main()
