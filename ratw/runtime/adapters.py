"""Beta-only adapters; native masks, bases, covariance estimates and gates stay fixed.

TIES handles BOTH original FusionBench sum and mean branches. Mean uses weighted
nonzero support mass, not task count. Spectral factors are computed unweighted.
"""
import gc
import hashlib
from pathlib import Path
import sys

import torch

from common import BL, FB, canonical

sys.path[:0] = [str(FB), str(BL)]
import bl_methods as bl
from fusion_bench.method.ties_merging.ties_merging_utils import topk_values_mask


def atomic_torch(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def weights_for(beta, tasks, gamma):
    assert set(beta['beta_raw']) == set(tasks) and len(set(tasks)) == len(tasks)
    assert set(beta['counts']) == set(tasks)
    if all(beta['counts'][t]['k'] == 0 for t in tasks):
        return torch.ones(len(tasks), dtype=torch.float32)
    p = torch.tensor([beta['beta_raw'][t] ** gamma for t in tasks], dtype=torch.float32)
    assert bool(torch.isfinite(p).all()) and bool((p > 0).all())
    return p / p.mean()


def mean_merge(vectors, weights, device):
    # Running weighted mean retains the native running-mean path for all ones.
    value = vectors[0].to(device).clone()
    mass = weights[0].to(device)
    for i in range(1, len(vectors)):
        w = weights[i].to(device)
        value += (vectors[i].to(device) - value) * (w / (mass + w))
        mass = mass + w
    return value


@torch.no_grad()
def spectral_factors(vectors, kind, device, fraction=None):
    """Native TSV-M or Iso-CTS factorization, with exact rank/padding conventions."""
    T = len(vectors)
    if kind == 'tsv_m':
        for i, value in enumerate(vectors):
            u, s, vh = torch.linalg.svd(value.to(device), full_matrices=False)
            if i == 0:
                U, S, V = torch.zeros_like(u), torch.zeros_like(s), torch.zeros_like(vh)
                rank = int(s.numel() * (1 / T))
            a, b = i * rank, (i + 1) * rank
            U[:, a:b], S[a:b], V[a:b, :] = u[:, :rank], s[:rank], vh[:rank, :]
        ranges = [(i * rank, (i + 1) * rank) for i in range(T)]
        common = None
    elif kind == 'iso_cts':
        combined = sum(v.to(device) for v in vectors)
        u, s, vh = torch.linalg.svd(combined, full_matrices=False)
        r = min(combined.shape)
        initial_common = int(r * fraction)
        task_total = round((r - initial_common) / T) * T
        c = r - task_total
        assert 0 <= c <= r
        rank = int((r - c) / T)
        uc, sc, vc = u[:, :c], s[:c], vh[:c, :]
        for i, value in enumerate(vectors):
            w = value.to(device)
            residual = w - uc @ uc.T @ w
            ut, st, vt = torch.linalg.svd(residual, full_matrices=False)
            if i == 0:
                U, S, V = torch.zeros_like(ut), torch.zeros_like(st), torch.zeros_like(vt)
            a, b = i * rank, (i + 1) * rank
            U[:, a:b], S[a:b], V[a:b, :] = ut[:, :rank], st[:rank], vt[:rank, :]
        a = T * rank
        U[:, a:a+c], S[a:a+c], V[a:a+c, :] = uc, sc, vc
        S = torch.ones_like(S) * S.mean()
        ranges = [(i * rank, (i + 1) * rank) for i in range(T)]
        common = (a, a + c)
    else:
        raise ValueError(kind)
    u1, _, v1 = torch.linalg.svd(U, full_matrices=False)
    u2, _, v2 = torch.linalg.svd(V, full_matrices=False)
    result=dict(u=(u1 @ v1).cpu(), s=S.cpu(), v=(u2 @ v2).cpu(),
                ranges=ranges, common=common, rank_per_task=rank)
    if kind=='tsv_m':
        result.update(native_u1=u1.cpu(),native_v1=v1.cpu(),native_u2=u2.cpu(),native_v2=v2.cpu(),
                      arithmetic='native five-factor torch.linalg.multi_dot')
    return result


@torch.no_grad()
def spectral_reconstruct(factor, weights, device):
    s = factor['s'].to(device).clone()
    for weight, (a, b) in zip(weights, factor['ranges']):
        s[a:b] *= weight.to(device)
    if 'native_u1' in factor:
        return torch.linalg.multi_dot((factor['native_u1'].to(device),factor['native_v1'].to(device),
            torch.diag(s),factor['native_u2'].to(device),factor['native_v2'].to(device)))
    # No re-isotropization and no recomputation of the native s_bar.
    return torch.linalg.multi_dot((factor['u'].to(device), torch.diag(s),
                                   factor['v'].to(device)))


@torch.no_grad()
def ties_merge(pre, experts, keys, weights, threshold, merge_func):
    """Streamed exact whole-vector trim/global-sign selection; fixed native structure."""
    K = threshold / 100 if threshold > 1 else threshold
    cuts = []
    for expert in experts:
        flat = torch.cat([(expert[k] - pre[k]).reshape(-1) for k in sorted(keys)])
        cuts.append(flat.abs().kthvalue(flat.numel() - int(flat.numel() * K)).values)
        del flat
    cuts = torch.stack(cuts)

    def trimmed(key):
        x = torch.stack([e[key] - pre[key] for e in experts])
        return x * (x.abs() >= cuts.view(-1, *([1] * (x.ndim - 1))))

    signs = {k: torch.sign(trimmed(k).sum(0)) for k in keys}
    # Native resolve_sign operates on one sorted, flattened vector.
    majority = torch.sign(torch.cat([signs[k].reshape(-1) for k in sorted(keys)]).sum())
    out = {}
    for k in keys:
        x, sign = trimmed(k), signs[k]
        sign[sign == 0] = majority
        keep = torch.where(sign.unsqueeze(0) > 0, x > 0, x < 0)
        selected = x * keep
        w = weights.view(-1, *([1] * (x.ndim - 1)))
        numerator = (selected * w).sum(0)
        if merge_func == 'sum':
            out[k] = numerator
        elif merge_func == 'mean':
            mass = ((selected != 0) * w).sum(0)
            # Clamp only EMPTY supports. Positive support below 1 must not be clipped.
            out[k] = numerator / torch.where(mass > 0, mass, torch.ones_like(mass))
        else:
            raise ValueError(merge_func)
    return out


@torch.no_grad()
def ace_mean(vectors, weights, device):
    # Official ACE uses stack/mean, unlike the running means of TSV/Iso.
    # Apply task coefficients before the native reduction. Uniform coefficients
    # use this same path and reproduce its summation order exactly.
    stack = torch.stack([v.to(device) for v in vectors])
    normalized = weights.to(device) / weights.to(device).mean()
    return (stack * normalized.reshape(-1, *([1] * vectors[0].ndim))).mean(dim=0)

@torch.no_grad()
def ace_factors(vectors, weights, eps, device, tau=0.3):
    """Weighted aggregation after native covariance estimation and native gate selection."""
    vectors = [v.to(device, dtype=torch.float32) for v in vectors]
    traces = torch.tensor([torch.trace(v.T @ v).item() for v in vectors])
    logs = torch.log(traces + 1e-12)
    gate_stat = torch.var(logs) / (torch.mean(logs).square() + 1e-12)
    flag = bool(gate_stat > tau)
    avg_trace = traces.mean().item()
    dim = vectors[0].shape[1]
    eye = torch.eye(dim, device=device)
    gs, hs = [], []
    A = torch.zeros((dim, dim), device=device)
    B = torch.zeros_like(vectors[0])
    for value, weight in zip(vectors, weights):
        X = value - value.mean(dim=0, keepdim=True)
        G = X.T @ X
        tr = torch.trace(G) + 1e-12
        if flag:
            G, e = G / tr, eps / tr
        else:
            e = eps
        H = G + e * eye
        gs.append(G)
        hs.append(H)
        B += weight.to(device) * (X @ H)
        A += weight.to(device) * H
    gsum = sum(w.to(device) * g for w, g in zip(weights, gs))
    C = gsum.mean(dim=0, keepdim=True)
    if flag:
        C = C / (avg_trace + 1e-12)
    matrix = A + C
    try:
        inverse = torch.linalg.inv(matrix)
    except RuntimeError:
        inverse = torch.linalg.pinv(matrix)
    core = B @ inverse
    result = dict(core=core.cpu(), flag=flag, gate_stat=float(gate_stat))
    if flag:
        hmean = A / weights.sum().to(device)
        residual = torch.zeros_like(vectors[0])
        for value, g, weight in zip(vectors, gs, weights):
            residual += weight.to(device) * (value @ (g - hmean))
        u, s, v = torch.linalg.svd(residual + core, full_matrices=False)
        result.update(u=u.cpu(), s=s.cpu(), v=v.cpu())
    return result


@torch.no_grad()
def ace_reconstruct(factor, k_frac, device):
    core = factor['core'].to(device).clone()
    if factor['flag']:
        s = factor['s'].to(device)
        k = int(s.numel() * k_frac)
        assert k > 0
        # Preserve the original operation ordering for numerical parity.
        core += s[:k].mean() * (factor['u'].to(device)[:, :k] @ factor['v'].to(device)[:k, :])
    return core


class Adapter:
    """One task set, with bounded in-memory structural caches and persistent native bases."""
    def __init__(self, method, pre, experts, cache_dir, fingerprint, device='cuda'):
        self.method, self.pre, self.experts = method, pre, experts
        self.keys = [k for k, v in pre.items() if v.is_floating_point()]
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir)
        self.fingerprint = fingerprint
        self._delta_key = self._delta = None
        self._ace_key = self._ace = None

    def vectors(self, key):
        return [e[key] - self.pre[key] for e in self.experts]

    @torch.no_grad()
    def spectral(self, weights, fraction=None):
        out = {}
        for key in self.keys:
            vectors = self.vectors(key)
            if vectors[0].ndim != 2:
                out[key] = mean_merge(vectors, weights, self.device).cpu()
                continue
            identity = canonical([self.fingerprint, self.method, fraction, key])
            digest = hashlib.sha256(identity.encode()).hexdigest()
            path = self.cache_dir / (digest + '.pt')
            if path.exists():
                factor = torch.load(path, map_location='cpu', weights_only=False)
                assert factor['identity'] == identity
            else:
                factor = spectral_factors(vectors, self.method, self.device, fraction)
                factor['identity'] = identity
                atomic_torch(factor, path)
                print('[FACTOR]', self.method, fraction, key, flush=True)
            out[key] = spectral_reconstruct(factor, weights, self.device).cpu()
        return out

    @torch.no_grad()
    def ace(self, weights, params):
        cache_key = canonical([params['eps'], weights.tolist()])
        if self._ace_key != cache_key:
            self._ace, self._ace_key = None, None
            gc.collect()
            factors = {}
            for unit in bl.ace_units(self.keys):
                vectors = [torch.cat([e[k] - self.pre[k] for k in unit], 0)
                           for e in self.experts]
                if vectors[0].ndim != 2:
                    assert len(unit) == 1
                    factors[unit] = dict(mean=ace_mean(vectors, weights, self.device).cpu())
                else:
                    factors[unit] = ace_factors(vectors, weights, params['eps'], self.device)
            self._ace, self._ace_key = factors, cache_key
        out = {}
        for unit, factor in self._ace.items():
            value = factor['mean'] if 'mean' in factor else ace_reconstruct(factor, params['k_frac'], self.device).cpu()
            for key, part in zip(unit, torch.split(value, [self.pre[k].shape[0] for k in unit], 0)):
                out[key] = part.contiguous()
        return out

    @torch.no_grad()
    def delta(self, params, weights):
        structure = {k: v for k, v in params.items() if k not in ('scaling_factor', 'alpha')}
        cache_key = canonical([structure, weights.tolist()])
        if self._delta_key == cache_key:
            return self._delta
        self._delta, self._delta_key = None, None
        gc.collect()
        if self.method == 'task_arithmetic':
            out = {}
            for key in self.keys:
                vectors = self.vectors(key)
                value = weights[0] * vectors[0]
                for i in range(1, len(vectors)):
                    value = value + weights[i] * vectors[i]
                out[key] = value
        elif self.method == 'ties_merging':
            out = ties_merge(self.pre, self.experts, self.keys, weights,
                             params['threshold'], params['merge_func'])
        elif self.method in ('tsv_m', 'iso_cts'):
            out = self.spectral(weights, params.get('common_space_fraction'))
        elif self.method == 'ace_merging':
            out = self.ace(weights, params)
        else:
            raise ValueError(self.method)
        self._delta, self._delta_key = out, cache_key
        return out

    @torch.no_grad()
    def state(self, params, weights):
        delta = self.delta(params, weights)
        scale = params['alpha'] if self.method == 'tsv_m' else params['scaling_factor']
        return {k: (self.pre[k] + scale * delta[k]).to(self.pre[k].dtype)
                if k in delta else self.pre[k].clone() for k in self.pre}
