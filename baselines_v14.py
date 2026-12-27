import torch
from torch import nn
from torch.nn import functional as F
class DeepFM(nn.Module):
    """Candidate-wise DeepFM over pooled symptom and candidate herb ID/BGE fields."""
    def __init__(self,sv,hv,a):
        super().__init__();d=a.dim; self.register_buffer('sv',F.pad(sv,(0,0,1,0)));self.register_buffer('hv',hv);self.sid=nn.Embedding(len(sv)+1,d,padding_idx=0);self.hid=nn.Embedding(len(hv),d);self.sp=nn.Linear(512,d);self.hp=nn.Linear(512,d);self.linear=nn.Linear(4*d,1);self.deep=nn.Sequential(nn.Linear(4*d,64),nn.ReLU(),nn.Dropout(a.dropout),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,symptoms,stats=None):
        mask=symptoms.ne(0).unsqueeze(-1); count=mask.sum(1).clamp_min(1);s=(self.sid(symptoms)*mask).sum(1)/count;v=self.sp((self.sv[symptoms]*mask).sum(1)/count);h=self.hid.weight;w=self.hp(self.hv);b,n=len(s),len(h);fields=torch.stack([s[:,None].expand(-1,n,-1),v[:,None].expand(-1,n,-1),h[None].expand(b,-1,-1),w[None].expand(b,-1,-1)],-2);x=fields.flatten(-2);fm=.5*(fields.sum(-2).square()-fields.square().sum(-2)).sum(-1);return self.linear(x).squeeze(-1)+self.deep(x).squeeze(-1)+fm
