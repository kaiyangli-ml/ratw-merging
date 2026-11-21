#!/usr/bin/env python3
"""Finalize, report and collect for the baseline stage (porting plan P2 / P7; the 2026-09-30 version is in
results/legacy_val256_2026-09-30/code/).

  aggregate.py select <n> <method>
      fb/sweep.py --finalize: every point of baselines_jobs.points(n, method) (grid + extension + long points [+ edge
      points]) must have a val result (fails loudly listing the missing ones); best = the highest val_avg, ties broken
      by point order (grid in expand() order, then the extension tags in sorted order, then edge points), i.e. Python's
      max() over that list. Writes, in the B/32 layout, runs/<n>/tuned_<method>/sweep.json ({"set", "method", "grid",
      "trials"}: the grid points) and sweep.points-<tag>.json ({"set", "method", "trials"}) per extension tag, and
      selected.json {"params", "val_avg", "n_trials", "selection", "merge": {mdir, tag, lambda}, "edge"}.
      ViT-L/14 (baselines_jobs.EDGE_RULES): if the selection sits on a grid edge with a rule and no edge.json exists
      yet, writes edge.json (the extra points) instead of selected.json; the runner then evaluates them and runs select
      again (final, one round).
  aggregate.py report <n> <name>
      assembles runs/<n>/<name>/test/c*.json into runs/<n>/<name>/report.json = the FusionBench taskpool report
      {task: {accuracy, loss}, ..., "average": {accuracy, loss}} (+ "selected" for tuned_<method>, as fb/sweep.py
      writes it; + "default" {"params", "merge"} for the default rows / pretrained)
  aggregate.py collect
      WORK/RESULTS.md: mean test accuracy per method x set (default and val-tuned rows, as fb/collect.py) with the
      selected hyper-parameters, plus the mean normalised accuracy (merged / individual fine-tuned test accuracy per
      task, from the experts' result.json) of every row
"""
import json
import os
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import baselines_jobs as B  # noqa: E402

SELECTION = "mean val accuracy, <=1000 val images/task"


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def load_points(n, method):
    """-> [(params, src, record or None)] in tie-break order."""
    d = B.tuned_dir(n, method) / "points"
    out = []
    for p, src in B.points(n, method):
        f = d / f"{B.pid(p)}.json"
        out.append((p, src, json.loads(f.read_text()) if f.exists() else None))
    return out


def best_of(recs):
    """Python max() over the ordered list: the first of the highest val_avg wins (sweep.py finalize)."""
    return max(recs, key=lambda r: r["val_avg"])


def select(n, method):
    n = str(n)
    pts = load_points(n, method)
    missing = [p for p, _, r in pts if r is None]
    if missing:
        raise SystemExit(f"select {n} {method}: {len(missing)} of {len(pts)} points have no val result yet, e.g. "
                         f"{missing[:5]}")
    recs = []
    for p, src, r in pts:
        assert B.canon(r["params"]) == B.canon(p), (p, r["params"])
        recs.append({**r, "src": src})
    trial = lambda r: {k: r[k] for k in ("params", "val_avg", "val_per_task", "seconds")}   # noqa: E731
    td = B.tuned_dir(n, method)
    _write(td / "sweep.json", {"set": n, "method": method, "grid": B.grid_of(method),
                               "trials": [trial(r) for r in recs if r["src"] == "grid"]})
    for tag in sorted({r["src"] for r in recs if r["src"] != "grid"}):
        _write(td / f"sweep.points-{tag}.json", {"set": n, "method": method,
                                                  "trials": [trial(r) for r in recs if r["src"] == tag]})
    best = best_of(recs)
    ef = B.edge_file(n, method)
    edge = None
    if B.edge_rules_active(method):
        evaluated = [r["params"] for r in recs]
        detected, new = B.edge_extension(method, evaluated, recs, best["params"])
        if not ef.exists():
            if new:
                _write(ef, {"round": 1, "selected_before": {"params": best["params"], "val_avg": best["val_avg"]},
                            "detected": detected, "points": new, "rules": "baselines_jobs.EDGE_RULES"})
                print(f"EDGE {n} {method}: selection {best['params']} on {detected}; queued {len(new)} points", flush=True)
                return
            edge = {"detected": detected, "extended": False}
        else:
            e = json.loads(ef.read_text())
            edge = {"round1": e, "extended": True, "still_on_edge": detected}
    mdir, tag, lam, _, _ = B.merge_spec(method, best["params"])
    sel = {"params": best["params"], "val_avg": best["val_avg"], "n_trials": len(recs),
           "selection": SELECTION + "; ties -> first in grid order, then extension tags in sorted order",
           "merge": {"mdir": mdir, "tag": tag, "lambda": lam}, "src": best["src"], "edge": edge,
           "backbone": C.BACKBONE, "variant": C.VARIANT}
    _write(td / "selected.json", sel)
    print(f"SELECTED {n} {method} {best['params']} val {best['val_avg']:.6f} ({len(recs)} points)", flush=True)


def report(n, name):
    n = str(n)
    tasks = C.task_sets()[n]
    d = B.runs_dir(n) / name
    chunks = sorted((d / "test").glob("c*.json"), key=lambda f: int(f.stem[1:]))
    per, merge, params = {}, set(), None
    for f in chunks:
        c = json.loads(f.read_text())
        per.update(c["report"])
        merge.add(json.dumps(c["merge"], sort_keys=True))
        params = c["params"]
    assert len(merge) == 1, f"test chunks of {d} come from different merges: {merge}"
    names = [C.fb_name(t) for t in tasks]
    missing = [t for t in names if t not in per]
    if missing:
        raise SystemExit(f"report {n} {name}: no test result for {missing}")
    rep = {t: per[t] for t in names}
    accs = [v["accuracy"] for v in rep.values()]
    losses = [v["loss"] for v in rep.values()]
    rep["average"] = {"accuracy": sum(accs) / len(accs), "loss": sum(losses) / len(losses)}
    m = json.loads(merge.pop())
    if name.startswith("tuned_") or name.startswith("rwhpo_"):     # rwhpo_*: reweight_transfer.py finalize (batch 6)
        sel = json.loads((d / "selected.json").read_text())
        assert B.canon(sel["params"]) == B.canon(params), (sel["params"], params)
        rep["selected"] = {k: sel[k] for k in ("params", "val_avg", "n_trials", "selection")}
        rep["selected"].update({"merge": m, "edge": sel.get("edge")})
    else:
        rep["default"] = {"params": params, "merge": m}
    if name in ("lot", "tuned_lot"):
        ex = C.WORK / "merged" / n / "lot" / "exemplars.json"
        if ex.exists():
            (d / "exemplars.json").write_text(ex.read_text())
    _write(d / "report.json", rep)
    print(f"REPORT {n} {name} test average {rep['average']['accuracy']:.6f}", flush=True)


def _individual():
    out = {}
    for t in C.all_tasks():
        f = C.ckpt_dir(t).parent / "result.json"
        if f.exists():
            r = json.loads(f.read_text())
            try:
                out[C.fb_name(t)] = (r["zero_shot"]["test"], r["final"]["test"])
            except (KeyError, TypeError):
                pass
    return out


def collect():
    ind = _individual()
    rows = ["pretrained", "simple_average"] + B.CORE + B.EXTRA
    L = [f"# Baselines, {C.BACKBONE} ({C.VARIANT})", "",
         "Mean test accuracy (%) over each set's tasks; 'default' = FusionBench's published hyper-parameters (TSV-M / LOT: "
         "the authors' val-free default), 'val-tuned' = best point of the coarse grid + fixed extension points on <= 1000 "
         "val images per task, one test evaluation. 'norm.' = mean over tasks of merged / individual fine-tuned test "
         "accuracy (%).", "",
         "| method | " + " | ".join(f"{n} default | {n} val-tuned | {n} norm. (tuned) " for n in B.SETS) + " |",
         "|---|" + "---|---|---|" * len(B.SETS)]
    chosen = []

    def rep(n, name):
        f = B.runs_dir(n) / name / "report.json"
        return json.loads(f.read_text()) if f.exists() else None

    def mean_norm(r, n):
        names = [C.fb_name(t) for t in C.task_sets()[n]]
        if not all(t in ind and t in r for t in names):
            return None
        return 100 * st.mean(r[t]["accuracy"] / ind[t][1] for t in names)
    for m in rows:
        cells = [m]
        for n in B.SETS:
            d = rep(n, m)
            t = rep(n, f"tuned_{m}") if m not in ("pretrained", "simple_average") else None
            cells.append("—" if not d else f"{100 * d['average']['accuracy']:.2f}")
            cells.append("n/a" if m in ("pretrained", "simple_average") else ("—" if not t else f"{100 * t['average']['accuracy']:.2f}"))
            src = t or d
            nm = mean_norm(src, n) if src else None
            cells.append("—" if nm is None else f"{nm:.1f}")
            if t:
                chosen.append(f"- {m}, {n} tasks: {t['selected']['params']} (val {100 * t['selected']['val_avg']:.2f}, "
                              f"{t['selected']['n_trials']} points)")
        L.append("| " + " | ".join(cells) + " |")
    if ind:
        cells = ["individual fine-tuned"]
        for n in B.SETS:
            names = [C.fb_name(t) for t in C.task_sets()[n]]
            ok = all(t in ind for t in names)
            cells += ["—", f"{100 * st.mean(ind[t][1] for t in names):.2f}" if ok else "—", "100.0"]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "Selected hyper-parameters:", ""] + chosen
    (C.WORK / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select(sys.argv[2], sys.argv[3])
    elif cmd == "report":
        report(sys.argv[2], sys.argv[3])
    elif cmd == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
