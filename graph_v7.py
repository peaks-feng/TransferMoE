"""Fold-local weighted graphs. No query prescription labels enter its graph."""
import numpy as np
import torch
from data_v7 import weights, duplicate_key, symptom_key, grouped_chunks

def rownorm(a):
    return a / np.maximum(a.sum(1,keepdims=True),1e-12)

def symnorm(a):
    d=1/np.sqrt(np.maximum(a.sum(1),1e-12)); return (d[:,None]*a*d[None,:]).astype(np.float32)

def knn(v,k):
    v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8); a=v@v.T; np.fill_diagonal(a,-np.inf)
    ix=np.argsort(-a,axis=1,kind='stable')[:,:min(k,len(v)-1)]; z=np.zeros_like(a)
    np.put_along_axis(z,ix,np.maximum(np.take_along_axis(a,ix,1),0),1)
    return np.maximum(z,z.T)

def build_graph(f,y,ids,sv,hv,gamma=0.,k=10,mode='multi',semantic=True):
    ns,nh=len(sv),len(hv); n=ns+nh
    ss=np.zeros((ns,ns),np.float32); sh=np.zeros((ns,nh),np.float32); hh=np.zeros((nh,nh),np.float32)
    hyp=np.zeros((n,n),np.float32); freq=np.zeros(nh,np.float32); counts=np.zeros(ns,np.float32)
    ws=weights(f,y,ids,gamma)
    for u in ids:
        s=np.array(f[u]); h=np.array(sorted(y[u])); w=ws[u]; fw=w*6/(5+len(h))
        ss[np.ix_(s,s)]+=w; hh[np.ix_(h,h)]+=fw; sh[np.ix_(s,h)]+=fw; counts[s]+=w; freq[h]+=fw
        if mode=='hyper':
            ix=np.r_[s,h+ns]; hyp[np.ix_(ix,ix)]+=w/len(ix)
    np.fill_diagonal(ss,0); np.fill_diagonal(hh,0)
    sems=knn(sv,k); semh=knn(hv,k)
    prior=freq/sum(ws.values()); direct=(sh+20*prior)/(counts[:,None]+20)
    ps=rownorm(np.log1p(ss)+sems); ph=rownorm(np.log1p(hh)+semh)
    # Isolated nodes retain their own distribution.
    ps+=np.diag((ps.sum(1)==0).astype(np.float32)); ph+=np.diag((ph.sum(1)==0).astype(np.float32))
    diffusion=(.6*direct+.2*(ps@direct)+.2*(direct@ph)).astype(np.float32)
    def block(s,h,c=None):
        a=np.zeros((n,n),np.float32); a[:ns,:ns]=s; a[ns:,ns:]=h
        if c is not None: a[:ns,ns:]=c; a[ns:,:ns]=c.T
        return symnorm(a)
    zs=np.zeros_like(ss); zh=np.zeros_like(hh)
    if mode=='semantic': matrices=[block(sems,semh)]
    elif mode=='light': matrices=[block(zs,zh,np.log1p(sh))]
    elif mode=='hyper': matrices=[symnorm(hyp)]
    else: matrices=[block(zs,zh,np.log1p(sh)),block(np.log1p(ss),np.log1p(hh))]
    if semantic and mode!='semantic': matrices.append(block(sems,semh))
    return np.stack(matrices),diffusion

class GraphStore:
    def __init__(self,f,y,ids,sv,hv,a,training):
        self.f=f; self.fold={}; self.tables=[]; self.device=a.device
        def make(rows):
            m,p=build_graph(f,y,rows,sv.numpy(),hv.numpy(),a.graph_gamma,a.semantic_k,a.graph if a.graph!='none' else 'multi',a.semantic_edges)
            return torch.from_numpy(m).to(a.device),p
        self.full=make(ids)
        if training and a.graph not in ('none','semantic'):
            if a.oof=='random': chunks=[c.tolist() for c in np.array_split(np.random.default_rng(a.split_seed).permutation(ids),a.folds)]
            else:
                key=lambda u: duplicate_key(f,y,u) if a.oof=='duplicate' else symptom_key(f,u)
                chunks=grouped_chunks(ids,key,a.folds,a.split_seed)
            for i,c in enumerate(chunks):
                self.fold.update({u:i for u in c}); self.tables.append(make([u for j,other in enumerate(chunks) if j!=i for u in other]))
    def groups(self,ids,training):
        if not training or not self.tables: return [(list(range(len(ids))),self.full[0])]
        groups={}
        for i,u in enumerate(ids): groups.setdefault(self.fold[u],[]).append(i)
        return [(ix,self.tables[k][0]) for k,ix in groups.items()]
    def diffuse(self,ids): return np.stack([self.full[1][self.f[u]].mean(0) for u in ids])
