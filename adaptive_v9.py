"""Fold-local empirical shrinkage and symptom-set retrieval; no query labels."""
import numpy as np
from collections import defaultdict
class AdaptiveRetriever:
    def __init__(self,table,vectors,k=20):
        self.t=table; self.v=np.asarray(vectors); self.k=k; self.keys=list(table.groups); self.sets=list(map(set,self.keys)); self.inv=defaultdict(list); self.cache={}
        for j,key in enumerate(self.keys):
            for s in key:self.inv[s].append(j)
        self.vec=np.stack([self.embed(k) for k in self.keys]); self.count=np.array([table.groups[k][0] for k in self.keys],np.float32)
        self.prob=np.stack([(table.groups[k][1][1]+10*table.prior[1])/(table.groups[k][0]+10) for k in self.keys]).astype(np.float32)
    def embed(self,key):
        x=self.v[list(key)].mean(0); return x/max(np.linalg.norm(x),1e-8)
    def query(self,symptoms):
        key=tuple(sorted(symptoms)); t=self.t
        if key in self.cache:return self.cache[key]
        n=t.sym_n[list(key)].astype(np.float32); p=(t.sym_sum[list(key),1]+20*t.prior[1])/(n[:,None]+20); base=p.mean(0)
        count,sums=t.groups.get(key,(0,None)); q=set(key)
        cand=np.array(sorted({j for s in key for j in self.inv[s] if self.keys[j]!=key}),dtype=np.int64)
        if not len(cand): cand=np.array([j for j,k in enumerate(self.keys) if k!=key],dtype=np.int64)
        neighbor=base
        if len(cand):
            jac=np.array([len(q&self.sets[j])/len(q|self.sets[j]) for j in cand]); cos=np.maximum(0,self.vec[cand]@self.embed(key)); sim=.7*jac+.3*cos
            ix=np.argsort(-sim,kind='stable')[:self.k]; w=sim[ix]**2*np.sqrt(self.count[cand[ix]])
            if w.sum()>1e-8: neighbor=(w@self.prob[cand[ix]])/w.sum()
        back=.7*base+.3*neighbor; alpha=5+15/(1+count/20)
        adaptive=(sums[1]+alpha*back)/(count+alpha) if count else back
        knn=(count*adaptive+10*neighbor)/(count+10)
        self.cache[key]=(adaptive.astype(np.float32),knn.astype(np.float32)); return self.cache[key]
