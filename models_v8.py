"""Field-adaptive attention and shared retrieval/ranking, full catalogue."""
import torch
from torch import nn
from torch.nn import functional as F

class FieldBlock(nn.Module):
    def __init__(self,n,d,a):
        super().__init__(); self.n=n; self.d=d; self.h=a.heads; self.p=a.dropout
        self.norm=nn.LayerNorm(d); self.norm2=nn.LayerNorm(d)
        self.qkv=nn.ModuleList(nn.Linear(d,3*d) for _ in range(n)) if a.field_qkv else nn.Linear(d,3*d)
        self.out=nn.Linear(d,d); self.drop=nn.Dropout(a.dropout)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(a.dropout),nn.Linear(2*d,d))
        self.gate=nn.Linear(d+4,1) if a.field_gate else None
        if self.gate is not None: nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
    def forward(self,x,c):
        z=self.norm(x)
        if self.gate is not None: z=z*2*self.gate(torch.cat([z,c[:,None].expand(-1,self.n,-1)],-1)).sigmoid()
        qkv=self.qkv(z) if isinstance(self.qkv,nn.Linear) else torch.stack([p(z[:,i]) for i,p in enumerate(self.qkv)],1)
        q,k,v=qkv.reshape(-1,self.n,3,self.h,self.d//self.h).permute(2,0,3,1,4).unbind(0)
        h=F.scaled_dot_product_attention(q,k,v,dropout_p=self.p if self.training else 0.)
        x=x+self.drop(self.out(h.transpose(1,2).reshape(-1,self.n,self.d)))
        return x+self.drop(self.ff(self.norm2(x)))

class HerbFormer(nn.Module):
    def __init__(self,sv,hv,a,unified=False):
        super().__init__(); d=a.dim; self.a=a; self.unified=unified; self.aux_logits=None
        self.register_buffer('sv',F.pad(sv,(0,0,1,0))); self.register_buffer('hv',hv)
        self.sid=nn.Embedding(len(sv)+1,d,padding_idx=0); self.hid=nn.Embedding(len(hv),d)
        self.sb=nn.Linear(512,d); self.hb=nn.Linear(512,d); self.sn=nn.LayerNorm(d); self.hn=nn.LayerNorm(d)
        if unified:
            self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,a.heads,2*d,a.dropout,activation='gelu',batch_first=True,norm_first=True),a.set_layers,enable_nested_tensor=False)
            self.cross=nn.MultiheadAttention(d,a.heads,dropout=a.dropout,batch_first=True); self.cn=nn.LayerNorm(d)
            self.ret_s=nn.Linear(d,d); self.ret_h=nn.Linear(d,d); self.ret_bias=nn.Parameter(torch.zeros(len(hv)))
        self.groups=[(0,2),(2,22),(22,25),(25,31),(31,37)]
        self.proj=nn.ModuleList(nn.Linear(r-l,d) for l,r in self.groups)
        self.inter=nn.Linear(2*d+2,d); self.field_id=nn.Parameter(torch.zeros(10,d))
        self.blocks=nn.ModuleList(FieldBlock(10,d,a) for _ in range(a.field_layers))
        self.head=nn.Sequential(nn.LayerNorm(10*d),nn.Linear(10*d,64),nn.GELU(),nn.Dropout(a.dropout),nn.Linear(64,1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.bias=nn.Parameter(torch.zeros(len(hv)))
        if a.dynamic_prior:
            self.prior_gate=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,1)); nn.init.zeros_(self.prior_gate[-1].weight); nn.init.zeros_(self.prior_gate[-1].bias)
    def forward(self,symptoms,stats=None,adj=None):
        if stats is None or stats.shape[-1]!=37: raise ValueError('need 37 fold-local statistics')
        mask=symptoms.ne(0); m=mask.unsqueeze(-1); count=mask.sum(1,keepdim=True).clamp_min(1)
        si=self.sid(symptoms); sb=self.sb(self.sv[symptoms]); hi=self.hid.weight; hb=self.hb(self.hv)
        pi=(si*m).sum(1)/count; pb=(sb*m).sum(1)/count; h=self.hn(hi+hb); s=self.sn(si+sb); b,n=stats.shape[:2]
        if self.unified: s=self.encoder(s,src_key_padding_mask=~mask)
        pooled=(s*m).sum(1)/count
        self.aux_logits=(self.ret_s(pooled)@self.ret_h(h).T)/(h.shape[-1]**.5)+self.ret_bias if self.unified and self.training else None
        conf=torch.cat([count.float().log1p()/3,stats[:,0,22:25]],-1)
        alpha=self.a.prior_strength
        if self.a.dynamic_prior: alpha=alpha*2*self.prior_gate(conf).sigmoid()
        prior=torch.logit(stats[...,21].clamp(1e-5,1-1e-5))
        cos=F.normalize((self.sv[symptoms]*m).sum(1),dim=-1)@F.normalize(self.hv,dim=-1).T
        out=[]
        for l in range(0,n,self.a.candidate_chunk):
            r=min(l+self.a.candidate_chunk,n); k=r-l
            def exp(x): return x[:,None].expand(-1,k,-1)
            hq=h[l:r][None].expand(b,-1,-1); ctx=exp(pooled)
            if self.unified:
                att,_=self.cross(hq,s,s,key_padding_mask=~mask,need_weights=False); ctx=self.cn(hq+att)
            z=stats[:,l:r]; tokens=[exp(pi),exp(pb),hi[l:r][None].expand(b,-1,-1),hb[l:r][None].expand(b,-1,-1)]
            tokens.extend(p(z[...,i:j]) for p,(i,j) in zip(self.proj,self.groups))
            tokens.append(self.inter(torch.cat([ctx*hq,(ctx-hq).abs(),cos[:,l:r,None],exp(count.float().log1p())],-1)))
            x=torch.stack(tokens,2).reshape(b*k,10,-1)+self.field_id; c=exp(conf).reshape(b*k,4)
            for block in self.blocks: x=block(x,c)
            out.append(self.head(x.flatten(1)).reshape(b,k))
        return torch.cat(out,1)+alpha*prior+self.bias
