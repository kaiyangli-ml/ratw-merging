import torch
import algorithms as alg

def wudi_checkpoints(V,C,pi,mode,steps):
    T=V.shape[0];initial=V.sum(0)
    if V.ndim!=3:return {s:(initial/T).detach().cpu().clone() for s in steps}
    norm2=torch.square(torch.norm(V.reshape(T,-1),p=2,dim=-1))
    assert bool((norm2>0).all())
    with torch.no_grad():
        prod=(C.unsqueeze(0)-V)@V.transpose(1,2);d=(prod.square()/norm2[:,None,None]).sum((1,2));w,fallback=alg.task_weights(mode,pi.to(V.device),d)
    if fallback:return {s:C.detach().cpu().clone() for s in steps}
    U=torch.nn.Parameter(initial);opt=torch.optim.Adam([U],lr=1e-5,weight_decay=0);out={}
    for i in range(1,max(steps)+1):
        product=(U.unsqueeze(0)-V)@V.transpose(1,2)
        loss=(product.square()/norm2[:,None,None]*w[:,None,None]).sum()
        opt.zero_grad();loss.backward();opt.step()
        if i in steps:out[i]=U.detach().cpu().clone()
    return out
