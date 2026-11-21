import torch
import fusion_bench.method.fisher_merging.fisher_merging as core
import algorithms as alg
ORIGINAL=core.merging_with_fisher_weights

@torch.no_grad()
def weighted(params,fishers,coeff,normalize,eps,reference,pi,mode,rows):
    # Compute the native global norm BEFORE applying our task/block priorities.
    norm=core.get_models_fisher_norm(params,fishers) if normalize else None
    if norm is not None:
        norm=1/(norm+eps);norm=norm/norm.sum()
    result={}
    for name,vs in params.items():
        dev=vs[0].device
        V=torch.stack(vs);F=torch.stack([f[name].to(dev) for f in fishers])+eps
        a=coeff.to(dev)
        if norm is not None:a=a*norm.to(dev)
        shape=(-1,)+(1,)*(V.ndim-1)
        H=F*a.reshape(shape)
        C=reference[name].to(dev)
        d=((V-C).square()*H).flatten(1).sum(1)
        q,fallback=alg.task_weights(mode,pi.to(dev),d)
        if fallback:result[name]=C.clone()
        else:
            H=H*q.reshape(shape)
            result[name]=(H*V).sum(0)/H.sum(0)
        assert torch.isfinite(result[name]).all(),name
        alg.record(rows,name,mode,d,q,fallback,0.)
    return result
