"""Light industrial modules and two complementary full-catalog experts."""
import torch
from torch import nn
from torch.nn import functional as F

class SE(nn.Module):
    def __init__(self,n):
        super().__init__(); self.net=nn.Sequential(nn.Linear(n,max(1,n//2)),nn.ReLU(),nn.Linear(max(1,n//2),n)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return x*(2*self.net(x.mean(-1)).sigmoid()).unsqueeze(-1)

class Gate(nn.Module):
    def __init__(self,c,h):
        super().__init__(); self.net=nn.Sequential(nn.Linear(c,16),nn.GELU(),nn.Linear(16,h)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,c):
        g=2*self.net(c).sigmoid(); return x*(g[:,None] if x.ndim==3 else g)

class CrossLayer(nn.Module):
    def __init__(self,d,r):
        super().__init__(); self.proj=nn.Sequential(nn.Linear(d,r,bias=False),nn.Linear(r,d))
    def forward(self,x0,x): return x+x0*self.proj(x)

class GraphEncoder(nn.Module):
    def __init__(self,sv,hv,a):
        super().__init__(); self.ns=len(sv); self.mode=a.graph; self.layers=a.graph_layers; self.drop=a.graph_dropout
        self.register_buffer('vectors',torch.cat([sv,hv])); self.id=nn.Embedding(len(sv)+len(hv),a.dim); self.proj=nn.Linear(512,a.dim)
        nrel=1 if a.graph in ('semantic','light','hyper') else 2
        nrel+=int(a.semantic_edges and a.graph!='semantic')
        self.rel=nn.Parameter(torch.zeros(a.graph_layers,nrel)); self.transforms=nn.ModuleList([nn.Linear(a.dim,a.dim,bias=False) for _ in range(a.graph_layers)]) if a.graph in ('multi','hyper') else nn.ModuleList()
    def forward(self,adj):
        x=self.id.weight+self.proj(self.vectors); levels=[x]
        for i in range(self.layers):
            z=adj
            if self.training and self.drop: z=F.dropout(z,self.drop,True)
            z=(z*self.rel[i].softmax(0)[:,None,None]).sum(0)@x
            x=F.gelu(self.transforms[i](z)) if len(self.transforms) else z
            levels.append(x)
        x=torch.stack(levels).mean(0); return F.pad(x[:self.ns],(0,0,1,0)),x[self.ns:]

def pool(x,s):
    mask=s.ne(0).unsqueeze(-1); return (x[s]*mask).sum(1)/mask.sum(1).clamp_min(1)

class Cross(nn.Module):
    def __init__(self,sv,hv,dim,dropout,stat_input,prior_strength,a):
        super().__init__(); self.stat_input=stat_input; self.prior_strength=prior_strength; self.a=a
        self.register_buffer('sv',F.pad(sv,(0,0,1,0))); self.register_buffer('hv',hv)
        self.sid=nn.Embedding(len(sv)+1,dim,padding_idx=0); self.hid=nn.Embedding(len(hv),dim)
        self.senc=nn.Sequential(nn.Linear(512+dim,dim),nn.LayerNorm(dim),nn.GELU()); self.henc=nn.Sequential(nn.Linear(512+dim,dim),nn.LayerNorm(dim),nn.GELU())
        self.graph=GraphEncoder(sv,hv,a) if a.graph!='none' else None
        nf=2+int(self.graph is not None); self.se_s=SE(nf) if a.se else None; self.se_h=SE(nf) if a.se else None
        # Separate ID/BGE fields for lightweight field gating / selected bilinear pairs.
        self.sb=nn.Linear(512,dim) if a.se or a.fibi else None; self.hb=nn.Linear(512,dim) if a.se or a.fibi else None
        self.bilinear=nn.ModuleList([nn.Sequential(nn.Linear(dim,a.bilinear_rank,bias=False),nn.Linear(a.bilinear_rank,dim,bias=False)) for _ in range(nf)]) if a.fibi else nn.ModuleList()
        d=4*dim+2+37*stat_input+ (2*dim if self.graph else 0)+dim*len(self.bilinear)
        self.cross=nn.ModuleList([CrossLayer(d,a.bilinear_rank) for _ in range(a.dcn_layers)])
        self.deep=nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,32),nn.GELU())
        self.out=nn.Linear(d+32,1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias); self.bias=nn.Parameter(torch.zeros(len(hv)))
        self.g1=Gate(dim+1+int(stat_input),64) if a.lhuc or a.ppnet else None; self.g2=Gate(dim+1+int(stat_input),32) if a.ppnet else None
    def forward(self,symptoms,stats=None,adj=None):
        mask=symptoms.ne(0).unsqueeze(-1); count=mask.sum(1).clamp_min(1)
        s=(self.senc(torch.cat([self.sid(symptoms),self.sv[symptoms]],-1))*mask).sum(1)/count
        h=self.henc(torch.cat([self.hid.weight,self.hv],-1)); b=len(s); n=len(h); sb=pool(self.sv,symptoms)
        length=count.float().log1p(); ctx=[s,length]
        if self.stat_input: ctx.append(stats[:,0,22:23])
        ctx=torch.cat(ctx,-1); gs=gh=None
        if self.graph:
            sg,gh=self.graph(adj); gs=pool(sg,symptoms)
        if self.sb is not None:
            sf=[pool(self.sid.weight,symptoms),self.sb(sb)]; hf=[self.hid.weight,self.hb(self.hv)]
            if self.graph: sf.append(gs); hf.append(gh)
            sf=torch.stack(sf,1); hf=torch.stack(hf,1)
            if self.se_s is not None:
                sf=self.se_s(sf); hf=self.se_h(hf); s=s+sf[:,:2].mean(1); h=h+hf[:,:2].mean(1)
                if self.graph: gs=sf[:,2]; gh=hf[:,2]
        se=s[:,None,:].expand(-1,n,-1); he=h[None,:,:].expand(b,-1,-1)
        cos=(F.normalize((self.sv[symptoms]*mask).sum(1),dim=-1)@F.normalize(self.hv,dim=-1).T).unsqueeze(-1)
        parts=[se,he,se*he,(se-he).abs(),cos,length[:,None,:].expand(-1,n,-1)]
        if self.stat_input: parts.append(stats)
        if self.graph: parts.extend([gs[:,None,:].expand(-1,n,-1)*gh[None,:,:],(gs[:,None,:]-gh[None,:,:]).abs()])
        for i,layer in enumerate(self.bilinear): parts.append(layer(sf[:,i])[:,None,:]*hf[None,:,i])
        x=torch.cat(parts,-1); xc=x
        for layer in self.cross: xc=layer(x,xc)
        if self.g1 is None: deep=self.deep(x)
        else:
            deep=self.g1(self.deep[1](self.deep[0](x)),ctx); deep=self.deep[4](self.deep[3](self.deep[2](deep)))
            if self.g2 is not None: deep=self.g2(deep,ctx)
        out=self.out(torch.cat([xc,deep],-1)).squeeze(-1)
        if self.prior_strength: out=self.prior_strength*torch.logit(stats[...,11 if getattr(self.a,"cross_prior5",False) else 21].clamp(1e-5,1-1e-5))+out
        return out+self.bias

class Direct(nn.Module):
    def __init__(self,sv,hv,dropout,a):
        super().__init__(); self.register_buffer('sv',F.pad(sv,(0,0,1,0))); self.ns=len(sv)
        self.graph=GraphEncoder(sv,hv,a) if a.graph!='none' else None
        self.net=nn.Sequential(nn.Linear(self.ns+512+1+(a.dim if self.graph else 0),256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(dropout),nn.Linear(256,128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,len(hv)))
        self.g1=Gate(513,256) if a.lhuc or a.ppnet else None; self.g2=Gate(513,128) if a.ppnet else None
        self.field=nn.Sequential(nn.Linear(3+int(bool(self.graph)),8),nn.GELU(),nn.Linear(8,3+int(bool(self.graph)))) if a.se else None
        if self.field: nn.init.zeros_(self.field[-1].weight); nn.init.zeros_(self.field[-1].bias)
        self.match=nn.Linear(128,a.dim) if a.matching or self.graph else None; self.herb=nn.Linear(512,a.dim) if a.matching and not self.graph else None
        if self.herb: self.register_buffer('hv',hv)
        if self.match: nn.init.zeros_(self.match.weight); nn.init.zeros_(self.match.bias)
    def forward(self,s,stats=None,adj=None):
        mask=s.ne(0).unsqueeze(-1); count=mask.sum(1).clamp_min(1); hot=torch.zeros((len(s),self.ns+1),device=s.device); hot.scatter_(1,s,1.)
        bge=pool(self.sv,s); length=count.float().log1p(); ctx=torch.cat([bge,length],1); parts=[hot[:,1:],bge,length]
        if self.graph: sg,hg=self.graph(adj); parts.append(pool(sg,s))
        if self.field:
            g=2*self.field(torch.stack([p.mean(-1) for p in parts],-1)).sigmoid(); parts=[p*g[:,i:i+1] for i,p in enumerate(parts)]
        x=self.net[2](self.net[1](self.net[0](torch.cat(parts,1))))
        if self.g1: x=self.g1(x,ctx)
        x=self.net[5](self.net[4](self.net[3](x)))
        if self.g2: x=self.g2(x,ctx)
        x=self.net[6](x); out=self.net[7](x)
        if self.match: out=out+(self.match(x)@F.normalize(hg if self.graph else self.herb(self.hv),dim=-1).T)/(self.match.out_features**.5)
        return out

class Tower(nn.Module):
    def __init__(self, symptom_names, herb_names, dim=32):
        super().__init__()
        self.symptom_embedding = nn.Embedding(len(symptom_names) + 1, dim, padding_idx=0)
        self.herb_embedding = nn.Embedding(len(herb_names), dim)
        self.register_buffer('symptom_names', F.pad(symptom_names, (0, 0, 1, 0)))
        self.register_buffer('herb_names', herb_names)
        self.symptom_tower = nn.Sequential(
            nn.Linear(dim + symptom_names.shape[1], 32),
            nn.ReLU(),
            nn.Linear(32, dim),
        )
        self.herb_tower = nn.Sequential(
            nn.Linear(dim + herb_names.shape[1], 32),
            nn.ReLU(),
            nn.Linear(32, dim),
        )

    def forward(self, symptoms, stats=None, adj=None):
        mask = symptoms.ne(0).unsqueeze(-1)
        symptom_vectors = torch.cat((self.symptom_embedding(symptoms), self.symptom_names[symptoms]), dim=-1)
        pooled = (symptom_vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        prescription_vectors = self.symptom_tower(pooled)
        herb_vectors = self.herb_tower(torch.cat((self.herb_embedding.weight, self.herb_names), dim=-1))
        return prescription_vectors @ herb_vectors.T
