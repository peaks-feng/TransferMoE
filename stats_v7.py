from collections import Counter, OrderedDict
from itertools import combinations
from data_v7 import weights,symptom_key,duplicate_key,grouped_chunks
"""Fold-isolated symptom/herb target encoding, cached by symptom set."""
import numpy as np

STAT_DIM = 8

class Statistics:
    def __init__(self, features, labels, ids, n_sym, n_herb, alpha=10., beta=10.):
        self.alpha, self.beta = alpha, beta
        self.global_sum = np.zeros((2,n_herb),np.float32)
        self.sym_sum = np.zeros((n_sym,2,n_herb),np.float32)
        self.sym_n = np.zeros(n_sym,np.int32)
        self.groups = {}
        for uid in ids:
            key = tuple(sorted(features[uid])); items = list(labels[uid]); w = 6/(5+len(items))
            self.global_sum[0,items] += 1; self.global_sum[1,items] += w
            for s in key:
                self.sym_n[s] += 1; self.sym_sum[s,0,items] += 1; self.sym_sum[s,1,items] += w
            if key not in self.groups:
                self.groups[key] = [0,np.zeros((2,n_herb),np.float32)]
            g = self.groups[key]; g[0] += 1; g[1][0,items] += 1; g[1][1,items] += w
        self.prior = self.global_sum / len(ids)
        self.cache = {}


class MultiScaleStatistics(Statistics):
    def __init__(self, features, labels, ids, n_sym, n_herb, scales, vectors, neighbors, k):
        super().__init__(features, labels, ids, n_sym, n_herb, 20., 20.)
        self.scales, self.neighbors, self.k = scales, neighbors, k
        self.keys = list(self.groups)
        self.vectors = vectors
        if neighbors:
            self.sets = [set(s) for s in self.keys]
            self.inverted = [[] for _ in range(n_sym)]
            for j,key in enumerate(self.keys):
                for s in key: self.inverted[s].append(j)
            self.vec = np.stack([self.embed(key) for key in self.keys])
            self.counts = np.array([self.groups[key][0] for key in self.keys])
    def embed(self,key):
        v = self.vectors[list(key)].mean(0)
        return v / max(np.linalg.norm(v), 1e-8)
    def transform(self, symptoms):
        key = tuple(sorted(symptoms))
        if key in self.cache: return self.cache[key]
        s = list(key); n = self.sym_n[s]; count, sums = self.groups.get(key,(0,0))
        base = self.prior
        cols = [base[0],base[1]]
        for scale in self.scales:
            p = (self.sym_sum[s]+scale*base)/(n[:,None,None]+scale)
            mean = p.mean(0)
            exact = (sums+scale*mean)/(count+scale)
            cols.extend([mean[0],mean[1],p[:,0].max(0),exact[0],exact[1]])
        # Confidence features repeated across candidate items.
        shape = base[0].shape
        cols.extend([np.full(shape,np.log1p(count)/10),np.full(shape,np.log1p(n.mean())/10),np.full(shape,np.log1p(n.min())/10)])
        if self.neighbors:
            # Lexical overlap first; semantic fallback for unseen symptoms.
            cand = sorted(set(j for i in s for j in self.inverted[i] if self.keys[j]!=key))
            if not cand: cand = [j for j,x in enumerate(self.keys) if x!=key]
            if cand:
                c = np.asarray(cand); q = set(s)
                jac = np.array([len(q & self.sets[j])/len(q | self.sets[j]) for j in c])
                cos = self.vec[c] @ self.embed(key)
                sim = .7*jac+.3*np.clip(cos,0,1)
                idx = np.argsort(-sim,kind='stable')[:self.k]; chosen=c[idx]; similarity=sim[idx]
                w = similarity**2 * np.sqrt(self.counts[chosen]); wsum=w.sum()
                if wsum>1e-8:
                    probs=np.stack([(self.groups[self.keys[j]][1]+5*base)/(self.counts[j]+5) for j in chosen])
                    neighbor=np.einsum('i,ihk->hk',w/wsum,probs)
                    confidence=float(similarity[0]); support=float(np.log1p(self.counts[chosen].sum())/10)
                else: neighbor=base; confidence=support=0.
            else: neighbor=base; confidence=support=0.
            cols.extend([neighbor[0],neighbor[1],np.full(shape,confidence),np.full(shape,support)])
        self.cache[key]=np.stack(cols,axis=-1).astype(np.float32)
        return self.cache[key]


class PairStatistics(MultiScaleStatistics):
    def __init__(self, features, labels, ids, n_sym, n_herb, scales, vectors,
                 neighbors, k, subsets=True, extra=True, pair_alpha=5., cache_size=512):
        super().__init__(features, labels, ids, n_sym, n_herb, scales, vectors, neighbors, k)
        self.subsets, self.extra, self.pair_alpha = subsets, extra, pair_alpha
        self.cache = OrderedDict(); self.cache_size=cache_size
        self.pairs={}
        if subsets:
            # Aggregate by unique symptom set rather than scanning every prescription again.
            for key,(n,sums) in self.groups.items():
                for pair in combinations(key,2):
                    if pair not in self.pairs:
                        self.pairs[pair]=[n,sums.copy()]
                    else:
                        self.pairs[pair][0]+=n; self.pairs[pair][1]+=sums

    def transform(self, symptoms):
        key=tuple(sorted(symptoms))
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        x=super().transform(key)
        s=list(key); n=self.sym_n[s]; count,sums=self.groups.get(key,(0,0))
        # Probability for a pair backs off to its constituent single symptoms.
        singles=(self.sym_sum[s]+5*self.prior)/(n[:,None,None]+5)
        mean=singles.mean(0); shape=self.prior[0].shape
        extra=[]
        if self.subsets:
            pp=[]; support=[]
            for i,j in combinations(range(len(s)),2):
                c,z=self.pairs.get((s[i],s[j]),(0,0))
                backoff=(singles[i]+singles[j])/2
                pp.append((z+self.pair_alpha*backoff)/(c+self.pair_alpha)); support.append(c)
            if pp:
                p=np.stack(pp); weights=np.asarray(support,dtype=np.float32)+1
                avg=np.average(p,axis=0,weights=weights); mx=p.max(0)
                supmax=max(support); supmean=np.mean(support)
            else:
                avg=mx=mean; supmax=supmean=0
            extra.extend([avg[0],avg[1],mx[0],mx[1],np.full(shape,np.log1p(supmax)/10),np.full(shape,np.log1p(supmean)/10)])
        if self.extra:
            # Independent alpha/beta pair (5,1), exact set confidence, lift and rank.
            exact=(sums+mean)/(count+1)
            co=self.sym_sum[s,0].max(0)
            exact_count=np.zeros(shape) if count==0 else sums[0]
            lift=np.clip(np.log((mean[0]+1e-5)/(self.prior[0]+1e-5)),-6,6)/6
            rank=np.empty(shape[0],dtype=np.float32)
            order=np.argsort(-exact[1],kind='stable'); rank[order]=np.arange(len(order),dtype=np.float32)/max(1,len(order)-1)
            extra.extend([exact[0],exact[1],np.log1p(co)/10,np.log1p(exact_count)/10,lift,rank])
        if extra: x=np.concatenate([x,np.stack(extra,axis=-1).astype(np.float32)],axis=-1)
        self.cache[key]=x
        if self.cache_size>0 and len(self.cache)>self.cache_size: self.cache.popitem(last=False)
        return x


class WeightedStatistics(PairStatistics):
    def __init__(self,features,labels,ids,ns,nh,vectors,gamma,cache_size=128):
        if gamma==0:
            super().__init__(features,labels,ids,ns,nh,[1.,5.,10.,20.],vectors,False,10,True,True,5.,cache_size)
            self.raw_support=Counter(symptom_key(features,u) for u in ids)
            return
        self.scales=[1.,5.,10.,20.]; self.neighbors=False; self.k=10; self.vectors=vectors
        self.subsets=True; self.extra=True; self.pair_alpha=5.; self.cache_size=cache_size; self.cache=OrderedDict()
        self.global_sum=np.zeros((2,nh),np.float32); self.sym_sum=np.zeros((ns,2,nh),np.float32); self.sym_n=np.zeros(ns,np.float32); self.groups={}
        ws=weights(features,labels,ids,gamma)
        for u in ids:
            key=symptom_key(features,u); items=sorted(labels[u]); w=ws[u]; fw=w*6/(5+len(items))
            self.global_sum[0,items]+=w; self.global_sum[1,items]+=fw
            for s in key:
                self.sym_n[s]+=w; self.sym_sum[s,0,items]+=w; self.sym_sum[s,1,items]+=fw
            if key not in self.groups: self.groups[key]=[0.,np.zeros((2,nh),np.float32)]
            g=self.groups[key]; g[0]+=w; g[1][0,items]+=w; g[1][1,items]+=fw
        self.prior=self.global_sum/sum(ws.values()); self.keys=list(self.groups); self.pairs={}
        for key,(n,z) in self.groups.items():
            for pair in combinations(key,2):
                if pair not in self.pairs: self.pairs[pair]=[n,z.copy()]
                else: self.pairs[pair][0]+=n; self.pairs[pair][1]+=z
        self.raw_support=Counter(symptom_key(features,u) for u in ids)

class Store:
    stat_dim=37; base_index=21; sharp_index=11
    def __init__(self,features,labels,ids,ns,nh,vectors,folds,seed,mode,gamma,need_oof=True):
        self.features=features; self.fold={}; self.tables=[]
        def make(rows): return WeightedStatistics(features,labels,rows,ns,nh,vectors,gamma)
        if need_oof:
            if mode=='random': chunks=[c.tolist() for c in np.array_split(np.random.default_rng(seed).permutation(ids),folds)]
            else:
                key=lambda u: duplicate_key(features,labels,u) if mode=='duplicate' else symptom_key(features,u)
                chunks=grouped_chunks(ids,key,folds,seed)
            for i,c in enumerate(chunks):
                self.fold.update({u:i for u in c}); self.tables.append(make([u for j,other in enumerate(chunks) if j!=i for u in other]))
        self.full=make(ids)
    def batch(self,ids,training=False):
        return np.stack([(self.tables[self.fold[u]] if training else self.full).transform(self.features[u]) for u in ids])
    def support(self,ids): return np.array([self.full.raw_support[symptom_key(self.features,u)] for u in ids])
