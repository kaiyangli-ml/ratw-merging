"""Task reweighting: preserve native per-task losses and solvers; aggregate objective changes."""
import time
import torch

MODES = ('baseline','beta','error','both')

def task_weights(mode, pi, d0=None):
    assert mode in MODES
    p=torch.as_tensor(pi)
    assert bool(torch.all(torch.isfinite(p) & (p>0)))
    w=p.clone() if mode in ('beta','both') else torch.ones_like(p)
    fallback=False
    if mode in ('error','both'):
        assert d0 is not None and bool(torch.all(torch.isfinite(d0)))
        fallback=bool(torch.any(d0<=1e-12))
        if not fallback:w=w/d0
    return w/w.mean(),fallback

def drift(C,V,G):
    e=C-V
    return ((e@G)*e).sum() if G.ndim==2 else (e.square()*G).sum()

def record(rows,name,mode,d,w,fallback,seconds):
    rows.append(dict(parameter=name,mode=mode,d0=None if d is None else d.detach().cpu().tolist(),
                     weights=w.detach().cpu().tolist(),fallback_to_reference=fallback,seconds=seconds))

@torch.no_grad()
def regmean_weighted(params,grams,reference,pi,ratio,original_merge,reduce_gram,mode,device,rows):
    result={}
    for name,vals in params.items():
        module=name.rsplit('.',1)[0]
        if not name.endswith('.weight') or module not in grams[0]:
            result[name]=torch.stack(vals,0).mean(0)
            continue
        t0=time.time();C=reference[name].to(device)
        ds=[]
        for v,g in zip(vals,grams):
            G=reduce_gram(g[module].to(device),ratio)
            ds.append(drift(C,v.to(device),G))
        d=torch.stack(ds);w,fallback=task_weights(mode,pi.to(device),d)
        if fallback:result[name]=reference[name].clone()
        else:
            # Use the original CPU inverse/transposition code on this one module.
            # Scalar task weights commute with RegMean's non-diagonal shrinkage.
            weighted=[{module:g[module]*float(w[t])} for t,g in enumerate(grams)]
            result.update(original_merge({name:vals},weighted,ratio,weight_transpose=True))
        record(rows,name,mode,d,w,fallback,time.time()-t0)
    return result

@torch.no_grad()
def lot_collect(pre,fts,make_model,exemplars,kind_fn,device):
    """Native LOT arithmetic with per-task sufficient statistics retained for reuse."""
    keys=[k for k,v in pre.items() if v.is_floating_point()]
    tvs=[{k:ft[k]-pre[k] for k in keys} for ft in fts]
    opt=None
    for tv in tvs:opt=dict(tv) if opt is None else {k:opt[k]+tv[k] for k in keys}
    opt={k:v/len(tvs) for k,v in opt.items()}
    XTX,XTT,stats={},{},{}
    for index,tv in enumerate(tvs):
        model=make_model({k:pre[k]+tv[k] if k in tv else pre[k] for k in pre}).to(device).eval()
        params=dict(model.named_parameters());feats={};hooks=[]
        for name in params:
            kind=kind_fn(name)
            if kind is None:continue
            mod=model.get_submodule(name.rsplit('.',1)[0])
            def hook(m,inp,out,name=name,kind=kind):
                if kind=='linear':feats[name]=inp[0].detach().reshape(-1,inp[0].shape[-1])
                else:
                    o=(out[0] if kind=='ln_first' else out[:,0,:]).detach().cpu()
                    o=o.reshape(-1,o.shape[-1]);w=params[name].detach().cpu();b=params[name[:-len('weight')]+'bias'].detach().cpu()
                    feats[name]=(o-b)/w
            hooks.append(mod.register_forward_hook(hook))
        model(pixel_values=exemplars[index].to(device))
        for h in hooks:h.remove()
        for name,X in feats.items():
            T=tv[name]
            if kind_fn(name)=='linear':
                gram=X.T@X;cross=gram@T.to(device).T
            else:gram=torch.sum(X**2,dim=0);cross=gram*T
            stats.setdefault(name,[]).append(gram.detach().cpu())
            XTX[name]=XTX[name]+gram if name in XTX else gram
            XTT[name]=XTT[name]+cross if name in XTT else cross
        del model,feats
        print(f'[lot statistics] {index+1}/{len(tvs)}',flush=True)
    for name in XTX:
        if kind_fn(name)=='linear':opt[name]=(torch.linalg.pinv(XTX[name])@XTT[name]).T.cpu()
        else:
            den=torch.where(XTX[name]==0,torch.tensor(1e-10),XTX[name]);opt[name]=XTT[name]/den
    return opt,stats,tvs

@torch.no_grad()
def lot_weighted(tvs,stats,reference_tv,pi,mode,kind_fn,device,rows,deployment_scale=1.0):
    result={k:sum(tv[k] for tv in tvs)/len(tvs) for k in tvs[0]}
    for name,grams in stats.items():
        t0=time.time();linear=kind_fn(name)=='linear';dev=device if linear else torch.device('cpu')
        C=reference_tv[name].to(dev)
        d=torch.stack([drift(C,tv[name].to(dev),g.to(dev)) for tv,g in zip(tvs,grams)])
        w,fallback=task_weights(mode,pi.to(dev),d)
        if fallback:result[name]=reference_tv[name].clone()/deployment_scale
        else:
            lhs=rhs=None
            for t,(tv,g) in enumerate(zip(tvs,grams)):
                G=g.to(dev)*w[t];V=tv[name].to(dev);cross=G@V.T if linear else G*V
                lhs=lhs+G if lhs is not None else G;rhs=rhs+cross if rhs is not None else cross
            if linear:result[name]=(torch.linalg.pinv(lhs)@rhs).T.cpu()
            else:result[name]=(rhs/torch.where(lhs==0,torch.tensor(1e-10),lhs)).cpu()
        record(rows,name,mode,d,w,fallback,time.time()-t0)
    return result

def wudi_weighted(task_vectors,reference_tv,pi,mode,iter_num,device,rows,exclude_keys=None,checkpoint=None):
    """Preserve native WUDI initialization, Adam, lr, norm denominator, iteration count and passthrough keys."""
    exclude_keys=exclude_keys or [];result={};checkpoint=checkpoint or {}
    for key in task_vectors[0]:
        if key in checkpoint:
            result[key]=checkpoint[key];continue
        t0=time.time();tvs=torch.stack([v[key].to(device) for v in task_vectors]);T=tvs.shape[0]
        initial=torch.sum(tvs,dim=0)
        if tvs.ndim==3 and key not in exclude_keys:
            norm2=torch.square(torch.norm(tvs.reshape(T,-1),p=2,dim=-1))
            if bool(torch.any(norm2<=0)):raise ValueError(f'Native WUDI has undefined zero-vector denominator: {key}')
            with torch.no_grad():
                C=reference_tv[key].to(device);product=(C.unsqueeze(0)-tvs)@tvs.transpose(1,2)
                d=(product.square()/norm2[:,None,None]).sum((1,2));w,fallback=task_weights(mode,pi.to(device),d)
            if fallback:U=C
            else:
                U=torch.nn.Parameter(initial)
                optimizer=torch.optim.Adam([U],lr=1e-5,weight_decay=0)
                for _ in range(iter_num):
                    product=(U.unsqueeze(0)-tvs)@tvs.transpose(1,2)
                    loss=torch.sum(torch.square(product)/norm2[:,None,None]*w[:,None,None])
                    optimizer.zero_grad();loss.backward();optimizer.step()
            result[key]=U.detach().cpu()
            record(rows,key,mode,d,w,fallback,time.time()-t0)
        else:result[key]=(initial/T).detach().cpu()
        del tvs,initial
        print(f'[wudi {mode}] {key} {time.time()-t0:.1f}s',flush=True)
    return result
