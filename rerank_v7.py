"""Fixed-weight fusion and OOF residual rankers. Outer labels are evaluation only."""
import argparse,json,hashlib,csv
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from data_v7 import load_data,duplicate_key,symptom_key,write_submission
from ranking_v7 import per_loss
from train_v7 import top5,per_f1,dump

ROOT=Path(__file__).resolve().parent

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def aligned(path,ids,nh,targets=None):
    with np.load(path,allow_pickle=False) as z:
        u=z['user_ids'].tolist(); x=z['scores']; ix={v:i for i,v in enumerate(u)}
        if len(ix)!=len(u) or set(u)!=set(ids) or x.shape!=(len(u),nh) or not np.isfinite(x).all(): raise ValueError('invalid score matrix '+str(path))
        idx=[ix[i] for i in ids]
        if targets is not None and ('targets' not in z or not np.array_equal(z['targets'][idx],targets)): raise ValueError('target mismatch')
        return x[idx].astype(np.float32)

def ranks(x):
    order=np.argsort(-x,axis=1,kind='stable'); r=np.empty_like(order); np.put_along_axis(r,order,np.broadcast_to(np.arange(x.shape[1]),x.shape),1); return r

def make_stat(f,y,ids,nh,ns,query):
    count=np.zeros(ns); sums=np.zeros((ns,nh),np.float32); prior=np.zeros(nh,np.float32); groups={}
    for u in ids:
        k=symptom_key(f,u); h=sorted(y[u]); w=6/(5+len(h)); prior[h]+=w
        for s in k: count[s]+=1; sums[s,h]+=w
        n,v=groups.setdefault(k,[0,np.zeros(nh,np.float32)]); groups[k][0]+=1; v[h]+=w
    prior/=len(ids); a=[]; b=[]; support=[]
    for u in query:
        k=symptom_key(f,u); ix=list(k); n,v=groups.get(k,(0,0)); support.append(n)
        vals=[]
        for alpha in (20,5):
            p=((sums[ix]+alpha*prior)/(count[ix,None]+alpha)).mean(0); vals.append((v+alpha*p)/(n+alpha))
        a.append(vals[0]); b.append(vals[1])
    return np.asarray(a,np.float32),np.asarray(b,np.float32),np.array(support)

def features(e,support,length,k):
    rr=[ranks(x) for x in e]; n,nh=e[0].shape; cs=[]; fs=[]; offsets=[0]; anchors=[]
    for i in range(n):
        c=np.flatnonzero(np.logical_or.reduce([r[i]<k for r in rr])); cs.append(c); cols=[]
        for x,r in zip(e,rr):
            v=x[i]; z=(v-v.mean())/max(float(v.std()),1e-6); rank=r[i,c]
            fifth=v[r[i]==4][0]; cols.extend([v[c],z[c],np.log1p(rank),1/(1+rank),v[c]-fifth])
        cols.extend([sum(r[i,c]<5 for r in rr)/len(rr),sum(r[i,c]<10 for r in rr)/len(rr),np.full(len(c),np.log1p(support[i])),np.full(len(c),np.log1p(length[i]))])
        fs.append(np.stack(cols,1)); offsets.append(offsets[-1]+len(c)); v=e[0][i,c]; anchors.append((v-v.mean())/max(float(v.std()),1e-6))
    return cs,np.concatenate(fs).astype(np.float32),np.array(offsets),np.concatenate(anchors).astype(np.float32)

class Residual(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x): return self.net(x).squeeze(-1)

def custom_objective(full_counts):
    # LightGBM gradients/Hessian for positive outside / negative inside pairs.
    def objective(pred,data):
        y=data.get_label(); g=np.zeros_like(pred); h=np.zeros_like(pred); off=0
        for size,n in zip(data.get_group(),full_counts):
            sl=slice(off,off+size); s=pred[sl]; t=y[sl]; order=np.argsort(-s,kind='stable'); inside=order[:5]; outside=order[5:]; neg=inside[t[inside]==0]; pos=outside[t[outside]>0]
            if len(neg) and len(pos):
                p=1/(1+np.exp(-np.clip(s[neg][None,:]-s[pos][:,None],-50,50))); w=2/(5+n)/max(1,len(neg)*len(pos)); grad=p*w; hh=p*(1-p)*w
                g[off+pos]-=grad.sum(1); g[off+neg]+=grad.sum(0); h[off+pos]+=hh.sum(1); h[off+neg]+=hh.sum(0)
            off+=size
        # Small pointwise term supplies signal where no crossing pair exists.
        p=1/(1+np.exp(-np.clip(pred,-50,50))); return g+.01*(p-y),h+.01*p*(1-p)+1e-6
    return objective

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data-dir',type=Path,default=ROOT/'data'); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--base-dir',type=Path,action='append',default=[]); p.add_argument('--predict-from',type=Path); p.add_argument('--oof-dir',type=Path,action='append',default=[]); p.add_argument('--base-test',type=Path,action='append',default=[])
    p.add_argument('--method',choices=['fusion','mlp','lambdamart','f1mart','xendcg'],default='fusion'); p.add_argument('--candidate-k',type=int,default=10); p.add_argument('--blend',type=float,default=.25); p.add_argument('--fusion-kind',choices=['rank','rrf','score'],default='rank'); p.add_argument('--weights',type=float,nargs='+'); p.add_argument('--epochs',type=int,default=8); p.add_argument('--trees',type=int,default=150); p.add_argument('--seed',type=int,default=2026); p.add_argument('--threads',type=int,default=4); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--ranking',choices=['lambda','boundary','soft','multi','none'],default='lambda'); p.add_argument('--rank-weight',type=float,default=.1); p.add_argument('--submit',action='store_true')
    a=p.parse_args(); source=a.predict_from
    if source:
        source=source.resolve(); saved=read(source/'config.json')
        keep={k:getattr(a,k) for k in ('output_dir','data_dir','device','threads','base_test','predict_from')}
        vars(a).update(saved); vars(a).update(keep); a.submit=True
    a.base_dir=[Path(b).resolve() for b in a.base_dir]; a.oof_dir=[Path(b).resolve() for b in a.oof_dir]; a.base_test=[Path(b).resolve() for b in a.base_test]
    if not a.base_dir: raise ValueError('at least one --base-dir is required')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    f,y,test,herbs,sym=load_data(a.data_dir); nh=len(herbs); ns=len(sym); sp=read(a.base_dir[0]/'split.json'); fit=sp['fit_ids']; va=sp['val_ids']; tid=sorted(test); cal=sp['calibration_ids'] if sp.get('independent_outer') else []
    if len(set(fit))!=len(fit) or len(set(va))!=len(va) or set(fit)&set(va+cal): raise ValueError('invalid split')
    if not 5<=a.candidate_k<=nh or not 0<=a.blend<=1 or min(a.epochs,a.trees,a.threads)<1 or a.rank_weight<0: raise ValueError('invalid parameters')
    if not source and a.method!='fusion' and len(a.oof_dir)!=len(a.base_dir): raise ValueError('one OOF directory per base required')
    if a.submit and len(a.base_test)!=len(a.base_dir): raise ValueError('one --base-test prediction directory per base required')
    def targets(ids):
        t=np.zeros((len(ids),nh),np.float32)
        for i,u in enumerate(ids): t[i,sorted(y[u])]=1
        return t
    tv=targets(va); ev=[]; et=[]; eo=[]; common=None
    for j,b in enumerate(a.base_dir):
        cfg=read(b/'config.json'); s=read(b/'split.json')
        if cfg.get('smoke') or any(s[k]!=sp[k] for k in ('fit_ids','val_ids','calibration_ids')): raise ValueError('base split mismatch')
        ev.append(aligned(b/'val_predictions.npz',va,nh,tv))
        if a.submit:
            d=a.base_test[j]; m=read(d/'config.json'); sm=read(d/'split.json')
            bp=Path(m.get('predict_from') or '.')
            matches=bp.resolve()==b.resolve() or (not bp.is_absolute() and (b.parent/bp).resolve()==b.resolve())
            if m.get('use_refit') or m.get('refit') or not matches or any(sm[k]!=sp[k] for k in ('fit_ids','val_ids','calibration_ids')): raise ValueError('test provenance mismatch; use checkpoint-only prediction')
            ignore={'output_dir','data_dir','features_dir','device','threads','predict_from','submit','refit','use_refit','audit_only'}
            if any(m.get(k)!=v for k,v in cfg.items() if k not in ignore): raise ValueError('base test config mismatch')
            et.append(aligned(d/'test_predictions.npz',tid,nh))
        if a.method!='fusion' and not source:
            d=a.oof_dir[j]; meta=read(d/'oof.json'); path=d/'oof.npz'
            if meta['config']!=cfg or meta['split']!=s or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']: raise ValueError('OOF provenance mismatch')
            folds=meta['folds']; seen=[]
            for fold in folds:
                h=fold['hold_ids']; tr=fold['fit_ids']+fold['calibration_ids']; seen+=h
                if set(tr)&set(h) or set(tr+h)!=set(fit): raise ValueError('OOF split invalid')
                if {duplicate_key(f,y,u) for u in tr}&{duplicate_key(f,y,u) for u in h}: raise ValueError('OOF duplicate leakage')
            if sorted(seen)!=sorted(fit): raise ValueError('OOF coverage mismatch')
            with np.load(path,allow_pickle=False) as z:
                for i,fold in enumerate(folds):
                    if sorted(z['user_ids'][z['fold_ids']==i].tolist())!=sorted(fold['hold_ids']): raise ValueError('OOF row mapping mismatch')
            if common is None: common=folds
            elif common!=folds: raise ValueError('OOF folds must match')
            eo.append(aligned(path,fit,nh))
    def add_stats(e,ids):
        x,z,s=make_stat(f,y,fit,nh,ns,ids); return e+[x,z],s,np.array([len(f[u]) for u in ids])
    ev,sv,lv=add_stats(ev,va)
    if a.submit: et,st,lt=add_stats(et,tid)
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('output directory not empty')
    dump(out/'config.json',vars(a)); dump(out/'split.json',sp)
    cc,_,_,_=features(ev,sv,lv,a.candidate_k); hits=np.array([tv[i,c].sum() for i,c in enumerate(cc)]); counts_val=tv.sum(1)
    dump(out/'candidate_diagnostics.json',dict(mean_candidates=float(np.mean([len(c) for c in cc])),recall=float((hits/counts_val).mean()),oracle_f1=float((2*np.minimum(5,hits)/(5+counts_val)).mean())))
    if a.method=='fusion':
        w=np.array(a.weights if a.weights is not None else [1]*len(a.base_dir)+[0,0],float)
        if len(w)!=len(ev) or (w<0).any() or w.sum()<=0: raise ValueError('bad weights')
        w/=w.sum()
        def predict(e,s,l):
            if a.fusion_kind=='score': z=e
            elif a.fusion_kind=='rrf': z=[1/(10+ranks(x)) for x in e]
            else: z=[1-ranks(x)/(nh-1) for x in e]
            return sum(wi*xi for wi,xi in zip(w,z))
    elif source:
        if a.method=='mlp':
            dev=torch.device(a.device); model=Residual(len(ev)*5+4).to(dev); model.load_state_dict(torch.load(source/'ranker.pt',map_location=dev,weights_only=True)); model.eval()
            torch.save(model.state_dict(),out/'ranker.pt')
            def delta(v):
                with torch.no_grad(): return np.concatenate([model(torch.from_numpy(v[i:i+8192]).to(dev)).cpu().numpy() for i in range(0,len(v),8192)])
        else:
            import lightgbm as lgb
            model=lgb.Booster(model_file=str(source/'ranker.txt')); model.save_model(str(out/'ranker.txt'))
            def delta(v): return model.predict(v)
    else:
        # Fold-local statistics use only the actual neural fitting subset, not inner selection labels.
        sa=np.zeros((len(fit),nh),np.float32); sb=sa.copy(); sup=np.zeros(len(fit)); ix={u:i for i,u in enumerate(fit)}
        for fold in common:
            h=fold['hold_ids']; idx=[ix[u] for u in h]; sa[idx],sb[idx],sup[idx]=make_stat(f,y,fold['fit_ids'],nh,ns,h)
        eo.extend([sa,sb]); del sa,sb
        c,x,offset,anchor=features(eo,sup,np.array([len(f[u]) for u in fit]),a.candidate_k); yy=np.concatenate([np.array([h in y[u] for h in cc],np.float32) for u,cc in zip(fit,c)]); counts=np.array([len(y[u]) for u in fit]); groups=np.diff(offset)
        if a.method=='mlp':
            dev=torch.device(a.device); model=Residual(x.shape[1]).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
            a.bce_mode='binary'; a.rank_warmup=0; a.rank_margin=.1; a.tau=.5; a.tau_min=.1; a.tau_decay=1.; a.hard_k=20
            for ep in range(1,a.epochs+1):
                model.train(); total=0
                perm=rng.permutation(len(fit))
                for start in range(0,len(fit),64):
                    batch=perm[start:start+64]; terms=[]
                    for i in batch:
                        sl=slice(offset[i],offset[i+1]); v=torch.from_numpy(x[sl]).to(dev); t=torch.from_numpy(yy[sl]).to(dev); score=torch.from_numpy(anchor[sl]).to(dev)+a.blend*model(v)
                        # Pointwise + cutoff loss; full label count, not only retrieved positives.
                        from ranking_v7 import cutoff_loss,soft_topk
                        b=nn.functional.binary_cross_entropy_with_logits(score,t); n=counts[i]; ss=score[None,:]; tt=t[None,:]
                        if a.ranking=='soft': r=1-2*(soft_topk(ss)*tt).sum()/(5+n)
                        elif a.ranking=='none': r=score.sum()*0
                        elif a.ranking=='multi': r=sum(w*cutoff_loss(ss,tt,k).mean()*(min(k,len(t))+t.sum())/(k+n) for k,w in [(5,.6),(10,.3),(20,.1)])
                        else: r=cutoff_loss(ss,tt,boundary=a.ranking=='boundary').mean()*(5+t.sum())/(5+n)
                        terms.append(b+a.rank_weight*r)
                    loss=torch.stack(terms).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); total+=float(loss.detach())*len(batch)
                print('epoch',ep,'loss',total/len(fit),flush=True)
            model.eval(); torch.save(model.state_dict(),out/'ranker.pt')
            def delta(v):
                with torch.no_grad(): return np.concatenate([model(torch.from_numpy(v[i:i+8192]).to(dev)).cpu().numpy() for i in range(0,len(v),8192)])
        else:
            import lightgbm as lgb
            obj={'lambdamart':'lambdarank','xendcg':'rank_xendcg','f1mart':custom_objective(counts)}[a.method]
            ds=lgb.Dataset(x,label=yy,group=groups)
            model=lgb.train(dict(objective=obj,metric='None',learning_rate=.03,num_leaves=15,max_depth=5,min_data_in_leaf=50,lambdarank_truncation_level=8,seed=a.seed,num_threads=a.threads,verbosity=-1,force_col_wise=True),ds,num_boost_round=a.trees); model.save_model(str(out/'ranker.txt'))
            def delta(v): return model.predict(v)
    if a.method!='fusion':
        def predict(e,s,l):
            if a.blend==0: return e[0].copy()
            cc,xx,oo,aa=features(e,s,l,a.candidate_k); dd=delta(xx); outscore=np.full_like(e[0],-1e9)
            for i,c in enumerate(cc):
                sl=slice(oo[i],oo[i+1]); v=dd[sl]
                if a.method!='mlp': v=(v-v.mean())/max(float(v.std()),1e-6)
                outscore[i,c]=aa[sl]+a.blend*v
            return outscore
    final=predict(ev,sv,lv); scores=per_f1(final,tv); report={'final_val_f1':float(scores.mean()),'anchor_f1':float(per_f1(ev[0],tv).mean()),'expert_f1':[float(per_f1(x,tv).mean()) for x in ev],'independent_outer':bool(sp.get('independent_outer') and all(read(b/'split.json').get('independent_outer') for b in a.base_dir)),'note':'fixed parameters; external base checkpoints may have used outer validation; repeated comparisons on the same outer set are exploratory'}
    if source and abs(report['final_val_f1']-read(source/'history.json')['final_val_f1'])>1e-5: raise RuntimeError('validation replay mismatch')
    dump(out/'history.json',report); print(report,flush=True); np.savez_compressed(out/'val_predictions.npz',user_ids=va,targets=tv,scores=final,support=sv,symptom_count=lv)
    groups={'all':sv>=0,'single':lv==1,'multi':lv>1,'unseen':sv==0,'support_1_5':(sv>=1)&(sv<=5),'support_6_20':(sv>=6)&(sv<=20),'support_gt20':sv>20}; dump(out/'group_metrics.json',{k:dict(n=int(m.sum()),f1=float(scores[m].mean()) if m.any() else None,anchor_f1=float(per_f1(ev[0],tv)[m].mean()) if m.any() else None) for k,m in groups.items()})
    top=top5(final)
    with (out/'val_details.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['user_id','symptom_count','support','truth_count','hits','f1','item_ids'])
        for i,u in enumerate(va): writer.writerow([u,int(lv[i]),int(sv[i]),len(y[u]),int(tv[i,top[i]].sum()),float(scores[i]),json.dumps(top[i].tolist())])
    if a.submit:
        pred=predict(et,st,lt); write_submission(out/'submission.csv',dict(zip(tid,top5(pred).tolist()))); np.savez_compressed(out/'test_predictions.npz',user_ids=tid,scores=pred)
if __name__=='__main__': main()
