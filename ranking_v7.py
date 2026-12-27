"""Per-query losses; all catalogue items compete. No quadratic catalogue tensor."""
import torch
from torch.nn import functional as F


def soft_topk(x,k=5,tau=.5):
    x=x.float()
    if x.shape[1]<=k: return x*0+1
    with torch.no_grad():
        lo=x.amin(1,keepdim=True)-40*tau; hi=x.amax(1,keepdim=True)+40*tau
        for _ in range(36):
            mid=(lo+hi)/2
            above=torch.sigmoid((x-mid)/tau).sum(1,keepdim=True)>k
            lo=torch.where(above,mid,lo); hi=torch.where(above,hi,mid)
        t=(lo+hi)/2; q=torch.sigmoid((x-t)/tau); d=q*(1-q)
        w=d/d.sum(1,keepdim=True).clamp_min(1e-12)
    return torch.sigmoid((x-t-(w*(x-x.detach())).sum(1,keepdim=True))/tau)


def cutoff_loss(x,y,k=5,boundary=False,margin=.1):
    k=min(k,x.shape[1]); n=y.sum(1)
    order=torch.argsort(x.detach(),dim=1,descending=True,stable=True)
    inside=torch.zeros_like(y,dtype=torch.bool).scatter_(1,order[:,:k],True)
    pos=(y>0)&~inside
    neg=inside&(y==0)
    # Only at most k inside negatives, against all outside positives.
    ix=order[:,:k]; nx=x.gather(1,ix); nm=neg.gather(1,ix)
    mask=pos.unsqueeze(2)&nm.unsqueeze(1)
    if boundary:
        # Easiest beneficial crossing: best omitted positive vs weakest selected negative.
        p=x.masked_fill(~pos,-torch.inf).amax(1); q=nx.masked_fill(~nm,torch.inf).amin(1)
        valid=pos.any(1)&nm.any(1)
        p=torch.where(valid,p,torch.zeros_like(p)); q=torch.where(valid,q,torch.zeros_like(q))
        r=F.softplus(q-p+margin)*valid
    else:
        r=(F.softplus(nx.unsqueeze(1)-x.unsqueeze(2))*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
    return r*2/(k+n)


def pointwise(x,y,mode='soft'):
    n=y.sum(1,keepdim=True); w=6/(5+n)
    if mode=='regression': return ((x.sigmoid()-y*w)**2).mean(1)
    b=F.binary_cross_entropy_with_logits(x,y*w if mode=='soft' else y,reduction='none').mean(1)
    return b*w.squeeze(1) if mode=='weighted' else b


def per_loss(x,y,a,epoch):
    b=pointwise(x,y,a.bce_mode)
    kind=a.ranking
    if not a.rank_weight or epoch<=a.rank_warmup or kind=='none': return b
    if kind=='legacy':
        pos=y.bool(); neg=x.masked_fill(pos,-torch.inf).topk(min(a.hard_k,x.shape[1]),dim=1).values
        valid=neg.isfinite(); neg=neg.masked_fill(~valid,0); mask=pos.unsqueeze(-1)&valid.unsqueeze(1)
        r=(F.softplus(neg.unsqueeze(1)-x.unsqueeze(-1))*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
        return b+a.rank_weight*r*6/(5+y.sum(1))
    if kind=='lambda': r=cutoff_loss(x,y)
    elif kind=='multi': r=sum(w*cutoff_loss(x,y,k) for k,w in [(5,.6),(10,.3),(20,.1)])
    elif kind=='boundary': r=cutoff_loss(x,y,boundary=True,margin=a.rank_margin)
    elif kind=='soft':
        tau=max(a.tau_min,a.tau*a.tau_decay**max(0,epoch-a.rank_warmup-1))
        r=1-2*(soft_topk(x,5,tau)*y).sum(1)/(5+y.sum(1))
    else: raise ValueError(kind)
    return b+a.rank_weight*r
