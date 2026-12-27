import torch
from types import SimpleNamespace
from ranking_v7 import per_loss,soft_topk
from torch.nn import functional as F

def main():
    torch.manual_seed(2026); torch.set_num_threads(2)
    x=torch.randn(3,25,requires_grad=True); y=torch.zeros_like(x); y[:,[1,5,7]]=1
    a=SimpleNamespace(bce_mode='soft',ranking='legacy',rank_weight=.005,rank_warmup=0,rank_margin=.1,tau=.5,tau_min=.1,tau_decay=1.,hard_k=20)
    neg=x.masked_fill(y.bool(),-torch.inf).topk(20,dim=1).values; mask=y.bool().unsqueeze(-1)&neg.isfinite().unsqueeze(1); neg=neg.masked_fill(~neg.isfinite(),0)
    r=(F.softplus(neg.unsqueeze(1)-x.unsqueeze(-1))*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
    expected=F.binary_cross_entropy_with_logits(x,y*6/(5+y.sum(1,keepdim=True)),reduction='none').mean(1)+.005*r*6/(5+y.sum(1))
    assert torch.equal(per_loss(x,y,a,1),expected)
    for labels in (y,torch.zeros_like(y),torch.ones_like(y)):
        for mode in ('legacy','lambda','multi','boundary','soft','none'):
            a.ranking=mode; assert torch.isfinite(torch.autograd.grad(per_loss(x,labels,a,1).mean(),x)[0]).all()
    q=soft_topk(x); assert torch.allclose(q.sum(1),torch.full((3,),5.),atol=1e-5)
    d=torch.randn_like(x); z=torch.randn_like(x); g=torch.autograd.grad((q*z).sum(),x)[0]; eps=.001
    fd=((soft_topk(x+eps*d)-soft_topk(x-eps*d))*z).sum()/(2*eps); assert torch.allclose(fd,(g*d).sum(),atol=.003,rtol=.01)
    print('PASS: V5 legacy loss equivalence, finite gradients, implicit Top-K derivative')
if __name__=='__main__': main()
