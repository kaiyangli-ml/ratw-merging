"""Inner solvers of ReForge++ (port of the original ViT-B/32 scheme, 2026-10-01).

Every function between the "verbatim" markers is a character-for-character copy of the B/32 reference
(dataset100/fb), checked by tests/test_reforge_cpu.py (source text and torch.equal on random cases):
  reforge_fb.py          _drift, _weighted_closed_form, solve_nb      (NB inner, eta > 0; = reforge+NB de9ec9f)
  phase1/reforge_gt.py   _finish_factory, _ascent, solve_anbr, check_measure_source, anbr_beta
  phase1/reforge_gt_bsum.py  solve_bsum, solve_nsum, solve_ident      (their `gt.` prefix resolves to this module)
Not ported (user decision): alpha-fair, P1, P1-IR, RegMean++, phase-2/3 switches.

Inners (reforge_pp.py refine --inner):
  sum   closed form with the S1/S2 sums (reforge_pp.collect, no solver call)
  nb    solve_nb; with --nb-search-eta one global eta (log [1e-3, 10]) is the 16th BO variable (NBeta)
  anbr  solve_anbr with beta = anbr_beta(beta_raw, gamma) (--beta-file, --gamma); beta == 1 is solve_nb bit for bit
  bsum  solve_bsum, one weighted closed form with pi = anbr_beta(beta_raw, gamma) (static beta-weighted sum)
  nsum  solve_nsum, one weighted closed form with w_t = (pi_t / D_t(M0)) / mean: the normalised beta-sum = ReForge++'s
        MAIN inner since 2026-10-03 (B/32: equal to ANB-R within noise in all 6 ISO-CTS cells, r1-r3; it is ANB-R's
        first proposal from U = M0, eta cancels); same d0 <= eps fallback to M0 as solve_anbr
  ident solve_ident, M = M0 (no reconstruction): the scale-only control
  nsumr local (Table 3 fixed round, 2026-10-12): solve_nsum_ref = nsum with the residual d_t evaluated at a separate
        reference unit Mref (reforge_pp refine --fixed-params ... --ref-dir R: R = ReForge r1's deployed output) while
        the ridge still pulls towards M0 = the --anchor-dir unit (A = initial ISO-CTS); with Mref == M0 it is solve_nsum
        bit for bit. Residual fallback (any d_t <= eps): returns None, the caller keeps R's deployed unit unscaled.
Every non-sum solver is called as solve_nb is called by refined_vector: fn(V, Gs, M0, lam, eta=, iters=, stats=);
a solver with attribute wants_ref (nsumr) also gets Mref=.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import config as C

gt = sys.modules[__name__]           # reforge_gt_bsum.solve_bsum calls gt._drift / gt._finish_factory / ...
# check_measure_source resolves relative anchor-chain entries against the cwd, then FB: the B/32 reference runs wrote
# chains relative to dataset100/fb. The port writes absolute chains, for which FB is never consulted.
FB = C.B32_ROOT / "fb"

INNERS = ("sum", "nb", "anbr", "bsum", "nsum", "ident", "nsumr")
ETA_INNERS = ("nb", "anbr")          # inners whose eta can be searched (--nb-search-eta); reforge_gt.ETA_INNERS minus the
                                     # not-ported alpha / p1ir
BETA_INNERS = ("anbr", "bsum", "nsum", "nsumr")       # inners that need --beta-file
REF_INNERS = ("nsumr",)              # local: inners that need --ref-dir (fixed mode only)


# ---- verbatim from dataset100/fb/reforge_fb.py ----
def _drift(U, Vt, Gt):
    diff = U - Vt
    return torch.sum((diff @ Gt) * diff)


def _weighted_closed_form(V, Gs, M0, lam, weights):
    in_dim = V.shape[2]
    A = lam * torch.eye(in_dim, device=V.device, dtype=V.dtype)
    B = lam * M0.clone()
    for idx in range(V.shape[0]):
        w = weights[idx]
        A = A + w * Gs[idx]
        B = B + w * (V[idx] @ Gs[idx])
    return torch.linalg.solve(A.T, B.T).T


@torch.no_grad()
def solve_nb(V, Gs, M0, lam, eta, iters, stats=None, tol=1e-6, eps=1e-12):
    assert eta > 0
    T = V.shape[0]
    Vd, Gd, M0d = V, Gs, M0
    lam = float(lam)
    d0 = torch.stack([_drift(M0d, Vd[t], Gd[t]) for t in range(T)])
    if stats is not None:
        stats["modules"] = stats.get("modules", 0) + 1

    def finish(U, fallback=False, iters_used=0):
        if stats is not None:
            dfin = torch.stack([_drift(U, Vd[t], Gd[t]) for t in range(T)])
            stats["fallback"] = stats.get("fallback", 0) + int(fallback)
            stats["iters_total"] = stats.get("iters_total", 0) + int(iters_used)
            stats["task_improved"] = stats.get("task_improved", 0) + int(torch.sum(dfin < d0 - eps))
            stats["task_total"] = stats.get("task_total", 0) + T
        return U

    if bool(torch.any(d0 <= eps)):
        return finish(M0d, fallback=True)
    c = (1.0 + eta) * d0
    U = M0d.clone()

    def slacks(X):
        return c - torch.stack([_drift(X, Vd[t], Gd[t]) for t in range(T)])

    s = slacks(U)
    m0 = float(torch.mean(1.0 / s))
    lam_eff = lam * m0

    def objective(X, sx):
        return float(torch.sum(torch.log(sx)) - lam_eff * torch.sum((X - M0d) ** 2))

    phi = objective(U, s)
    iters_used = 0
    for _ in range(int(iters)):
        w = (1.0 / s) / m0
        U_prop = _weighted_closed_form(Vd, Gd, M0d, lam, w)
        delta = U_prop - U
        alpha = 1.0
        accepted = False
        for _ in range(30):
            cand = U + alpha * delta
            sc = slacks(cand)
            if bool(torch.all(sc > 0)):
                phic = objective(cand, sc)
                if phic >= phi:
                    accepted = True
                    break
            alpha *= 0.5
        iters_used += 1
        if not accepted:
            break
        rel = abs(phic - phi) / max(abs(phi), 1.0)
        U, s, phi = cand, sc, phic
        if rel < float(tol):
            break
    return finish(U, iters_used=iters_used)
# ---- end verbatim ----


# ---- verbatim from dataset100/fb/phase1/reforge_gt.py ----
def _finish_factory(V, Gs, d0, T, stats, eps):
    """reforge_fb.solve_nb's `finish` (same stats keys)."""
    def finish(U, fallback=False, iters_used=0):
        if stats is not None:
            dfin = torch.stack([_drift(U, V[t], Gs[t]) for t in range(T)])
            stats["fallback"] = stats.get("fallback", 0) + int(fallback)
            stats["iters_total"] = stats.get("iters_total", 0) + int(iters_used)
            stats["task_improved"] = stats.get("task_improved", 0) + int(torch.sum(dfin < d0 - eps))
            stats["task_total"] = stats.get("task_total", 0) + T
        return U
    return finish


def _ascent(V, Gs, M0, lam, c, make, iters, tol, finish, trace):
    """solve_nb's iteration / acceptance loop with pluggable weights and objective.
    make(s0) -> (weights(s), objective(X, s)); c = IR bound (T,). trace (list or None) gets one entry per state."""
    T = V.shape[0]
    U = M0.clone()

    def slacks(X):
        return c - torch.stack([_drift(X, V[t], Gs[t]) for t in range(T)])

    s = slacks(U)
    weights, objective = make(s)
    phi = objective(U, s)
    if trace is not None:
        trace.append({"iter": 0, "phi": phi, "min_slack": float(torch.min(s)), "step": None, "U": U})
    iters_used = 0
    for _ in range(int(iters)):
        w = weights(s)
        U_prop = _weighted_closed_form(V, Gs, M0, lam, w)
        delta = U_prop - U
        alpha = 1.0
        accepted = False
        for _ in range(30):
            cand = U + alpha * delta
            sc = slacks(cand)
            if bool(torch.all(sc > 0)):
                phic = objective(cand, sc)
                if phic >= phi:
                    accepted = True
                    break
            alpha *= 0.5
        iters_used += 1
        if not accepted:
            break
        rel = abs(phic - phi) / max(abs(phi), 1.0)
        U, s, phi = cand, sc, phic
        if trace is not None:
            trace.append({"iter": iters_used, "phi": phi, "min_slack": float(torch.min(s)), "step": alpha, "U": U})
        if rel < float(tol):
            break
    return finish(U, iters_used=iters_used)
# ---- end verbatim ----


# ---- verbatim from dataset100/fb/phase1/reforge_gt.py ----
@torch.no_grad()
def solve_anbr(V, Gs, M0, lam, eta, beta, iters, stats=None, tol=1e-6, eps=1e-12, trace=None):
    """Asymmetric Nash (ANB-R, B'). beta: (T,) task weights (mean 1). beta == 1 reproduces solve_nb exactly."""
    assert eta > 0
    T = V.shape[0]
    lam = float(lam)
    beta = torch.as_tensor(beta, dtype=V.dtype, device=V.device)
    assert beta.shape == (T,) and bool(torch.all(beta > 0))
    d0 = torch.stack([_drift(M0, V[t], Gs[t]) for t in range(T)])
    if stats is not None:
        stats["modules"] = stats.get("modules", 0) + 1
    finish = _finish_factory(V, Gs, d0, T, stats, eps)
    if bool(torch.any(d0 <= eps)):
        return finish(M0, fallback=True)
    c = (1.0 + eta) * d0

    def make(s0):
        m0 = float(torch.mean(beta * (1.0 / s0)))
        lam_eff = lam * m0

        def objective(X, sx):
            return float(torch.sum(beta * torch.log(sx)) - lam_eff * torch.sum((X - M0) ** 2))
        return (lambda s: (beta * (1.0 / s)) / m0), objective

    return _ascent(V, Gs, M0, lam, c, make, iters, tol, finish, trace)
# ---- end verbatim ----


# ---- verbatim from dataset100/fb/phase1/reforge_gt.py ----
def check_measure_source(path, n, anchor_chain):
    """Reviewer guard (2026-09-30): a measure.py file must be for this task set and for this anchor (or an ancestor in
    its chain, e.g. the round-1 anchor of an iterated run); a plain {task: value} json passes unchecked. The 20-task
    names are a subset of the 50-task ones and regmean / iso_cts files share task names, so load_task_values alone
    would accept a file measured for another set or anchor without complaint. Returns the source record."""
    d = json.loads(Path(path).read_text())
    src = {"path": str(Path(path).resolve())}
    if "n" in d and "anchor_dir" in d:
        src.update({k: d.get(k) for k in ("n", "method", "anchor_dir", "gpu")})
        assert str(d["n"]) == str(n), f"{path}: measured for n={d['n']}, this run is n={n}"
        def res(c):                                      # meta.json chains hold paths relative to fb/ (the cwd
            q = Path(c)                                  # of the runs that wrote them); jobs run from fb/ or phase1/
            if not q.is_absolute():
                q = next((x for x in (Path.cwd() / q, FB / q) if x.exists()), q)
            return str(q.resolve())
        chain = [res(c) for c in anchor_chain]
        assert str(Path(d["anchor_dir"]).resolve()) in chain, \
            f"{path}: measured on anchor {d['anchor_dir']}, which is not in this run's anchor chain {chain}"
        src["anchor_is_run_anchor"] = str(Path(d["anchor_dir"]).resolve()) == chain[-1]
    return src
# ---- end verbatim ----


# ---- verbatim from dataset100/fb/phase1/reforge_gt.py ----
def anbr_beta(raw, gamma):
    b = np.asarray(raw, dtype=np.float64) ** float(gamma)
    assert np.all(b > 0)
    return (b / b.mean()).tolist()
# ---- end verbatim ----


# ---- verbatim from dataset100/fb/phase1/reforge_gt_bsum.py ----
@torch.no_grad()
def solve_bsum(V, Gs, M0, lam, pi, stats=None, eps=1e-12):
    T = V.shape[0]
    w = torch.as_tensor(pi, dtype=V.dtype, device=V.device)
    assert w.shape == (T,) and bool(torch.all(w > 0))
    d0 = torch.stack([gt._drift(M0, V[t], Gs[t]) for t in range(T)])
    finish = gt._finish_factory(V, Gs, d0, T, stats, eps)
    return finish(gt._weighted_closed_form(V, Gs, M0, float(lam), w), iters_used=1)


@torch.no_grad()
def solve_nsum(V, Gs, M0, lam, pi, stats=None, eps=1e-12):
    T = V.shape[0]
    pi = torch.as_tensor(pi, dtype=V.dtype, device=V.device)
    assert pi.shape == (T,) and bool(torch.all(pi > 0))
    d0 = torch.stack([gt._drift(M0, V[t], Gs[t]) for t in range(T)])
    if stats is not None:
        stats["modules"] = stats.get("modules", 0) + 1
        if "_d_log" in stats:                         # local diagnostic (MB_DUMP_D): d_t(M0) of this module
            stats["_d_log"].append([float(x) for x in d0.tolist()])
    finish = gt._finish_factory(V, Gs, d0, T, stats, eps)
    if bool(torch.any(d0 <= eps)):
        return finish(M0, fallback=True)
    r = pi / d0
    w = r / float(torch.mean(r))
    return finish(gt._weighted_closed_form(V, Gs, M0, float(lam), w), iters_used=1)


@torch.no_grad()
def solve_ident(V, Gs, M0, lam, stats=None):
    """'ident' (scale-only control, 2026-10-02): no reconstruction, the module stays at the anchor (M = M0); only the
    segment scales of refined_vector act. lambda / eta / beta are ignored."""
    if stats is not None:
        stats["modules"] = stats.get("modules", 0) + 1
    return M0.clone()
# ---- end verbatim ----


# ------------------------------------------------------------------------------------------------ local: Table 3
@torch.no_grad()
def solve_nsum_ref(V, Gs, M0, lam, pi, Mref, stats=None, eps=1e-12):
    """solve_nsum with d_t = _drift(Mref, V_t, G_t) at the reference unit Mref instead of at M0; the weighted closed
    form keeps M0 as its ridge centre. Same ops in the same order as solve_nsum, so Mref == M0 reproduces it bitwise.
    Returns None on the residual fallback (any d_t <= eps); refined_vector then keeps Mref (deployed, no rescaling)."""
    T = V.shape[0]
    pi = torch.as_tensor(pi, dtype=V.dtype, device=V.device)
    assert pi.shape == (T,) and bool(torch.all(pi > 0))
    assert Mref.shape == M0.shape and Mref.device == M0.device, (Mref.shape, M0.shape, Mref.device, M0.device)
    d0 = torch.stack([_drift(Mref, V[t], Gs[t]) for t in range(T)])
    if stats is not None:
        stats["modules"] = stats.get("modules", 0) + 1
        if "_d_log" in stats:
            stats["_d_log"].append([float(x) for x in d0.tolist()])
    finish = _finish_factory(V, Gs, d0, T, stats, eps)
    if bool(torch.any(d0 <= eps)):
        finish(Mref, fallback=True)
        return None
    r = pi / d0
    w = r / float(torch.mean(r))
    return finish(_weighted_closed_form(V, Gs, M0, float(lam), w), iters_used=1)


# ------------------------------------------------------------------------------------------------ port helpers
def inner_solver(inner, beta=None):
    """The solver refined_vector calls for a non-sum inner, with solve_nb's call signature.
    nb: solve_nb itself (reforge_fb unchanged); anbr / bsum / nsum / ident: reforge_gt(_bsum).inner_solver."""
    if inner == "nb":
        return solve_nb
    if inner == "anbr":
        return lambda V, Gs, M0, lam, eta, iters, stats=None: solve_anbr(V, Gs, M0, lam, eta, beta, iters, stats)
    if inner == "bsum":
        assert beta is not None, "--inner bsum needs --beta-file"
        return lambda V, Gs, M0, lam, eta, iters, stats=None: solve_bsum(V, Gs, M0, lam, beta, stats)
    if inner == "nsum":
        assert beta is not None, "--inner nsum needs --beta-file"
        return lambda V, Gs, M0, lam, eta, iters, stats=None: solve_nsum(V, Gs, M0, lam, beta, stats)
    if inner == "ident":
        return lambda V, Gs, M0, lam, eta, iters, stats=None: solve_ident(V, Gs, M0, lam, stats)
    if inner == "nsumr":                                  # local (Table 3): d_t at the reference R
        assert beta is not None, "--inner nsumr needs --beta-file"

        def fn(V, Gs, M0, lam, eta, iters, stats=None, Mref=None):
            assert Mref is not None, "--inner nsumr needs --ref-dir (refine --fixed-params only)"
            return solve_nsum_ref(V, Gs, M0, lam, beta, Mref, stats)
        fn.wants_ref = True
        return fn
    raise ValueError(inner)


def load_task_values(path, key, tasks):
    """reforge_gt.load_task_values with task-name aliases: json {task: value}, or a measure output (its `key` entry);
    keys may be data names (the port) or FusionBench names (B/32 records, e.g. fb/phase1/measure_1a). Values in `tasks`
    order."""
    d = json.loads(Path(path).read_text())
    if isinstance(d.get(key), dict):
        d = d[key]
    d = {C.data_name(t): v for t, v in d.items()}
    tasks = [C.data_name(t) for t in tasks]
    missing = [t for t in tasks if t not in d]
    assert not missing, f"{path}: no {key} for {missing}"
    vals = [float(d[t]) for t in tasks]
    assert all(math.isfinite(v) for v in vals), f"{path}: non-finite {key}"
    return vals


def load_params(spec):
    """reforge_gt.load_params: json string or file holding one params dict, a list of them, or a result.json
    (-> its best.params). Entries may carry '_inner', '_gamma', '_label'."""
    try:
        is_file = Path(spec).is_file()
    except OSError:                                      # a long inline json string
        is_file = False
    d = json.loads(Path(spec).read_text()) if is_file else json.loads(spec)
    items = d if isinstance(d, list) else [d]
    out = []
    for e in items:
        if isinstance(e.get("best"), dict):              # a result.json
            e = dict(e["best"]["params"])
        elif isinstance(e.get("params"), dict):
            e = dict(e["params"], **{k: v for k, v in e.items() if k.startswith("_")})
        out.append(dict(e))
    return out
