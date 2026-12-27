"""V8 backbone with an optional positive-association feature residual."""
import torch
from torch import nn
from torch.nn import functional as F
from models_v8 import HerbFormer

class KnowledgeFormer(HerbFormer):
    def __init__(self,sv,hv,a,unified=False,knowledge=None):
        super().__init__(sv,hv,a,unified)
        self.has_knowledge=knowledge is not None
        if self.has_knowledge:
            self.register_buffer('knowledge',F.pad(torch.as_tensor(knowledge,dtype=torch.float32),(0,0,1,0)))
            self.knowledge_head=nn.Sequential(nn.Linear(4,a.dim),nn.GELU(),nn.Dropout(a.dropout),nn.Linear(a.dim,1))
            nn.init.zeros_(self.knowledge_head[-1].weight); nn.init.zeros_(self.knowledge_head[-1].bias)
    def forward(self,symptoms,stats=None,adj=None):
        z=super().forward(symptoms,stats,adj)
        if not self.has_knowledge: return z
        mask=symptoms.ne(0); count=mask.sum(1,keepdim=True).clamp_min(1)
        k=self.knowledge[symptoms]*mask.unsqueeze(-1)
        mean=k.sum(1)/count; mx=k.amax(1); coverage=k.gt(0).sum(1)/count
        p=stats[...,21]; feat=torch.stack((mean,mx,coverage,p),-1)
        # Absent edge is unknown, never a negative label or a forced penalty.
        residual=self.knowledge_head(feat).squeeze(-1)*mx.gt(0)
        return z+residual
