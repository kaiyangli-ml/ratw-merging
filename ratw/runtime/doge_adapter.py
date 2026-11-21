import torch
from bidict import bidict
from doge_official import DOGE_TA_Algorithm as Native
import algorithms as alg
# Serialization compatibility only; preserve the upstream algorithm.
Native._config_mapping=bidict(Native._config_mapping)

def losses(v,delta,coeff):
    merged=(v*coeff[:,None,None]).sum(0)+delta*coeff.sum()
    return (v*(v-merged)).sum(-1).square().sum(-1)

class WeightedDOGE(Native):
    def configure_weights(self,mode,pi,reference_delta,rows):
        self.transfer_mode=mode;self.transfer_pi=pi;self.reference_delta=reference_delta
        self.transfer_rows=rows;self.transfer_weights={};self.fallback_names=set()
    def taskvector_loss(self,layer_vectors,layer_delta,layer_lamdas):
        if self.transfer_mode=='baseline':return super().taskvector_loss(layer_vectors,layer_delta,layer_lamdas)
        key=next(k for k,v in self.delta.items() if v is layer_delta)
        if key not in self.transfer_weights:
            with torch.no_grad():
                C=self.reference_delta[key].to(layer_vectors.device)
                d=(layer_vectors*(layer_vectors-C)).sum(-1).square().sum(-1)
                q,fb=alg.task_weights(self.transfer_mode,self.transfer_pi.to(d.device),d)
                if fb:self.fallback_names.add(key)
                self.transfer_weights[key]=q.detach()
                alg.record(self.transfer_rows,key,self.transfer_mode,d,q,fb,0.)
        return (losses(layer_vectors,layer_delta,layer_lamdas)*self.transfer_weights[key]).sum()


# Bundle v2 (2026-10-10): closed-form gradient of the same loss (see PROTOCOL_V2.json); RW_DOGE_FAST=0 = autograd.
import os as _os


def _optimize_delta_fast(self, task_vectors):
    import torch.nn as nn
    if self.delta is None:
        self.delta = {k: nn.Parameter(torch.zeros_like(v, device=self.device).detach()) for k, v in task_vectors[0].items()}
    optimizer = torch.optim.Adam(self.delta.values(), lr=1e-4)
    for layer_name in task_vectors[0].keys():
        V = torch.stack([vec[layer_name] for vec in task_vectors]).to(self.device)
        lam = torch.stack([lamdas[layer_name] for lamdas in self.lamdas]).to(self.device)
        d = self.delta[layer_name]
        q = None
        with torch.no_grad():
            if self.transfer_mode != 'baseline':
                if layer_name not in self.transfer_weights:
                    C = self.reference_delta[layer_name].to(V.device)
                    dd = (V * (V - C)).sum(-1).square().sum(-1)
                    qq, fb = alg.task_weights(self.transfer_mode, self.transfer_pi.to(dd.device), dd)
                    if fb: self.fallback_names.add(layer_name)
                    self.transfer_weights[layer_name] = qq.detach()
                    alg.record(self.transfer_rows, layer_name, self.transfer_mode, dd, qq, fb, 0.)
                q = self.transfer_weights[layer_name]
            c = lam.sum()
            B = (V * (V - (V * lam.view(-1, 1, 1)).sum(0))).sum(-1)
        P = self.projection[layer_name]
        for _ in range(400):
            optimizer.zero_grad()
            with torch.no_grad():
                E = B - c * torch.einsum("trc,rc->tr", V, d)
                if q is not None:
                    E = E * q.view(-1, 1)
                g = (-2 * c) * torch.einsum("tr,trc->rc", E, V)
                g.sub_(P @ g)
            d.grad = g
            optimizer.step()
            d.grad = None
        del V, B


if _os.environ.get('RW_DOGE_FAST', '1') == '1':
    WeightedDOGE.optimize_delta = _optimize_delta_fast


# Bundle v2 (2026-10-11): cached DOGE-TA run() (see PROTOCOL_V2.json); RW_DOGE_CACHE=0 -> the official run().
_CACHE = {}
_NATIVE_RUN = Native.run


@torch.no_grad()
def _cached_run(self, modelpool):
    if _os.environ.get('RW_DOGE_CACHE', '1') != '1':
        return _NATIVE_RUN(self, modelpool)
    from fusion_bench.modelpool import BaseModelPool
    if not isinstance(modelpool, BaseModelPool):
        modelpool = BaseModelPool(modelpool)
    with self.profile("load model"):
        pretrained_model = modelpool.load_model("_pretrained_")
    key = tuple(modelpool.model_names)
    C = _CACHE.setdefault(key, {})
    if "tv" not in C:
        C["tv"] = self.compute_task_vectors(modelpool, pretrained_model)
        C["norm"] = [{k: torch.norm(v) for k, v in tv.items()} for tv in C["tv"]]
        C["uu"] = {}
        C["flat"] = [self.state_dict_to_vector({k: v.cpu() for k, v in tv.items()}) for tv in C["tv"]]
        C["kth"] = {}
    task_vectors = C["tv"]
    self.lamdas = [{ln: self.config.lamda / nv for ln, nv in nd.items()} for nd in C["norm"]]
    self.projection = {}
    for layer_name in task_vectors[0].keys():
        if layer_name not in C["uu"]:
            for i, vector in enumerate(task_vectors):
                layer_vector = vector[layer_name].to(self.device)
                u, s, v = torch.linalg.svd(layer_vector, full_matrices=False)
                if i == 0:
                    sum_u = torch.zeros_like(u, device=layer_vector.device)
                reduced_index_s = int(s.shape[0] / len(task_vectors))
                sum_u[:, i * reduced_index_s: (i + 1) * reduced_index_s] = u[:, :reduced_index_s]
            u_u, s_u, v_u = torch.linalg.svd(sum_u, full_matrices=False)
            C["uu"][layer_name] = (u_u.cpu(), s.shape[0])
        u_u, smin = C["uu"][layer_name]
        u_u = u_u.to(self.device)
        self.projection[layer_name] = torch.matmul(u_u[:, : int(smin / self.config.subspace)],
                                                   u_u[:, : int(smin / self.config.subspace)].T)
    self.optimize_delta(task_vectors)
    del self.projection
    self.delta = {k_: p_.detach().cpu() for k_, p_ in self.delta.items()}
    self.lamdas = [{k_: p_.cpu() for k_, p_ in lamdas.items()} for lamdas in self.lamdas]
    flat_vectors, vector_masks = [], []
    for idx, flat_vector in enumerate(C["flat"]):
        kk = (idx, self.config.K)
        if kk not in C["kth"]:
            K = self.config.K
            if K > 1:
                K /= 100
            M = flat_vector.unsqueeze(0)
            n_, d_ = M.shape
            C["kth"][kk] = M.abs().kthvalue(d_ - int(d_ * K), dim=1, keepdim=True)[0]
        flat_vectors.append(flat_vector)
        vector_masks.append((flat_vector.unsqueeze(0).abs() >= C["kth"][kk]).squeeze())
    flat_delta = self.state_dict_to_vector(self.delta)
    adjusted_vectors = [self.vector_to_state_dict((fv + flat_delta) * vm, self.delta)
                        for fv, vm in zip(flat_vectors, vector_masks)]
    merged = {}
    for layer_name in adjusted_vectors[0].keys():
        layer_vectors = torch.stack([vec[layer_name] for vec in adjusted_vectors], dim=0)
        layer_lamdas = torch.stack([lamdas[layer_name] for lamdas in self.lamdas], dim=0)
        merged[layer_name] = (layer_vectors * layer_lamdas.view(-1, 1, 1)).sum(dim=0)
    final_state_dict = {}
    pretrained_sd = pretrained_model.state_dict(keep_vars=True)
    for k, v in pretrained_sd.items():
        final_state_dict[k] = v + merged[k] if k in merged else v
    pretrained_model.load_state_dict(final_state_dict)
    self.print_profile_summary()
    return pretrained_model


WeightedDOGE.run = _cached_run
