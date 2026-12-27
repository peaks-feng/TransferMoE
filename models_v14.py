"""Non-Transformer residual mixture of experts, compatible with plain Cross weights."""
import torch
from torch import nn
from torch.nn import functional as F
from models_v7 import Cross, CrossLayer

class ResidualMoE(Cross):
    def __init__(self, sv, hv, a):
        super().__init__(sv,hv,a.dim,a.dropout,a.stat_input,a.prior_strength,a)
        d=a.dim; w=a.moe_width; self.branches=tuple(a.moe_branches.split(',')); self.scale=a.moe_scale
        self.moe_proj=nn.Linear(37,d)
        self.moe_se=nn.Sequential(nn.Linear(3,8),nn.GELU(),nn.Linear(8,3))
        self.moe_bilinear=nn.ModuleList([nn.Linear(d,d,bias=False) for _ in range(3)])
        self.moe_fibi=nn.Sequential(nn.Linear(6*d,w),nn.GELU(),nn.Linear(w,1))
        self.moe_dcn_in=nn.Linear(4*d+39,w)
        self.moe_dcn=nn.ModuleList([CrossLayer(w,a.bilinear_rank) for _ in range(2)])
        self.moe_dcn_out=nn.Linear(w,1)
        self.moe_deep=nn.Sequential(nn.Linear(4*d+39,w),nn.GELU(),nn.Dropout(a.dropout),nn.Linear(w,w//2),nn.GELU(),nn.Linear(w//2,1))
        self.moe_prior=nn.Linear(d+6,1)
        self.moe_gate=nn.Sequential(nn.Linear(d+6,16),nn.GELU(),nn.Linear(16,len(self.branches)))
        for layer in (self.moe_fibi[-1],self.moe_dcn_out,self.moe_deep[-1],self.moe_prior,self.moe_gate[-1]):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    def forward(self,symptoms,stats=None,adj=None):
        mask=symptoms.ne(0).unsqueeze(-1); count=mask.sum(1).clamp_min(1)
        s=(self.senc(torch.cat([self.sid(symptoms),self.sv[symptoms]],-1))*mask).sum(1)/count
        h=self.henc(torch.cat([self.hid.weight,self.hv],-1)); b,n=len(s),len(h)
        se=s[:,None,:].expand(-1,n,-1); he=h[None,:,:].expand(b,-1,-1)
        cos=(F.normalize((self.sv[symptoms]*mask).sum(1),dim=-1)@F.normalize(self.hv,dim=-1).T).unsqueeze(-1)
        length=count.float().log1p()
        x=torch.cat([se,he,se*he,(se-he).abs(),cos,length[:,None,:].expand(-1,n,-1),stats],-1)
        base=self.out(torch.cat([x,self.deep(x)],-1)).squeeze(-1)
        p5=stats[...,11].clamp(1e-5,1-1e-5); p20=stats[...,21].clamp(1e-5,1-1e-5)
        base=base+self.prior_strength*torch.logit(p5 if self.a.cross_prior5 else p20)+self.bias
        if self.branches==('none',): return base
        top=p5.topk(min(6,n),dim=1).values
        ctx=torch.cat([s,length,stats[:,0,22:25],top[:,:1],top[:,:1]-top[:,-1:]],-1)
        gate=self.moe_gate(ctx).softmax(-1) if self.a.moe_gate=='dynamic' else torch.full((b,len(self.branches)),1/len(self.branches),device=x.device,dtype=x.dtype)
        residual=[]
        for branch in self.branches:
            if branch=='fibi':
                fields=torch.stack([se,he,self.moe_proj(stats)],-2)
                g=2*self.moe_se(fields.mean(-1)).sigmoid(); weighted=fields*g.unsqueeze(-1)
                pairs=[(0,1),(0,2),(1,2)]
                z=[layer(v[...,i,:])*v[...,j,:] for v in (fields,weighted) for layer,(i,j) in zip(self.moe_bilinear,pairs)]
                r=self.moe_fibi(torch.cat(z,-1)).squeeze(-1)
            elif branch=='dcn':
                z0=self.moe_dcn_in(x); z=z0
                for layer in self.moe_dcn: z=layer(z0,z)
                r=self.moe_dcn_out(z).squeeze(-1)
            elif branch=='deep': r=self.moe_deep(x).squeeze(-1)
            elif branch=='prior': r=self.moe_prior(ctx).tanh()*(torch.logit(p20)-torch.logit(p5))
            else: raise ValueError(branch)
            residual.append(r)
        weighted=torch.stack(residual,-1)*gate[:,None,:]
        self.last_gate=gate.detach(); self.last_residual=(self.scale*weighted).detach().abs().mean(1)
        return base+self.scale*weighted.sum(-1)
