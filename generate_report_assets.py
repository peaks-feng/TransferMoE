import argparse,csv,json
from pathlib import Path
import numpy as np

def metrics(scores,y,k=5):
    k=min(k,y.shape[1]); ix=np.argsort(-scores,axis=1,kind='stable')[:,:k]; rel=np.take_along_axis(y,ix,1); h=rel.sum(1); n=y.sum(1); discount=1/np.log2(np.arange(k)+2); ideal=(np.arange(k)[None,:]<n[:,None])*discount
    f=2*h/(k+n)
    return dict(f1=float(f.mean()),precision=float((h/k).mean()),recall=float((h/np.maximum(n,1)).mean()),ndcg=float(((rel*discount).sum(1)/np.maximum(ideal.sum(1),1e-12)).mean()),hit_rate=float((h>0).mean()),coverage=float(len(np.unique(ix))/y.shape[1])),f,ix

def write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r));
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--results-dir',type=Path,default=Path('results'));p.add_argument('--output-dir',type=Path,default=Path('report_assets'));p.add_argument('--reference',default='D2');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    rows=[]; groups=[]; ks=[]; gates=[]; paired=[]; runs={}; curves=[]; tails=[]
    for f in sorted(a.results_dir.rglob('val_predictions.npz')):
        d=f.parent; name=str(d.relative_to(a.results_dir)); z=np.load(f,allow_pickle=False); y=z['targets']; scores=z['scores']; m,per,ix=metrics(scores,y); cfg=json.loads((d/'config.json').read_text(encoding='utf-8')) if (d/'config.json').exists() else {}; hist=json.loads((d/'history.json').read_text(encoding='utf-8')) if (d/'history.json').exists() else {}; rr=[r for v in hist.get('validation',{}).values() for r in v]; rows.append(dict(run=name,**m,seed=cfg.get('seed'),split=cfg.get('split_sha256'),fit_fraction=cfg.get('fit_fraction',1),parameters=sum(v[0]['parameters'] for v in hist.get('validation',{}).values() if v),seconds=sum(r['seconds'] for r in rr),peak_cuda_mb=max([r.get('peak_cuda_mb') or 0 for r in rr],default=0)))
        for k in [1,3,5,10,20]: ks.append(dict(run=name,k=k,**metrics(scores,y,k)[0]))
        s=z['support']; l=z['symptom_count']; masks={'unseen':s==0,'1-5':(s>=1)&(s<=5),'6-20':(s>=6)&(s<=20),'>20':s>20,'single':l==1,'two':l==2,'3+':l>=3}
        for g,mask in masks.items():
            if mask.any(): groups.append(dict(run=name,group=g,n=int(mask.sum()),f1=float(per[mask].mean())))
        meta=d/'analysis_metadata.npz'; cluster=None
        if meta.exists():
            q=np.load(meta,allow_pickle=False); assert np.array_equal(q['user_ids'],z['user_ids']); cluster=q['symptom_key']; freq=q['herb_frequency']; order=np.argsort(-freq,kind='stable'); n=len(order); pred=np.zeros_like(y); np.put_along_axis(pred,ix,1,axis=1)
            for label,ids in [('head',order[:int(.2*n)]),('middle',order[int(.2*n):int(.5*n)]),('tail',order[int(.5*n):])]:
                den=y[:,ids].sum(); tails.append(dict(run=name,group=label,recall=float((pred[:,ids]*y[:,ids]).sum()/den) if den else None,recommendations=int(pred[:,ids].sum()),coverage=int((pred[:,ids].sum(0)>0).sum())/max(1,len(ids))))
        runs[name]=(z['user_ids'],y,per,cluster,cfg.get('split_sha256'))
        if (d/'gate_predictions.npz').exists():
            q=np.load(d/'gate_predictions.npz'); assert np.array_equal(q['user_ids'],z['user_ids']);
            for g,mask in masks.items():
                if mask.any():
                    for j,b in enumerate(q['branches']): gates.append(dict(run=name,group=g,expert=b,weight=float(q['gate'][mask,j].mean()),weighted_abs_residual=float(q['weighted_abs_residual'][mask,j].mean())))
        for expert,rs in hist.get('validation',{}).items():
            for r in rs: curves.append(dict(run=name,expert=expert,**r))
    if a.reference in runs:
        u,y,p0,c,sp=runs[a.reference]; rng=np.random.default_rng(2026)
        for name,(v,t,p1,cc,ss) in runs.items():
            if name==a.reference or not np.array_equal(u,v) or not np.array_equal(y,t):continue
            diff=p0-p1
            if c is not None:
                _,inv=np.unique(c,return_inverse=True); sums=np.bincount(inv,weights=diff); counts=np.bincount(inv); draws=[(lambda j:sums[j].sum()/counts[j].sum())(rng.integers(len(sums),size=len(sums))) for _ in range(5000)]; method='symptom_cluster'
            else: draws=[diff[rng.integers(len(diff),size=len(diff))].mean() for _ in range(5000)];method='record_unclustered'
            lo,hi=np.quantile(draws,[.025,.975]);paired.append(dict(reference=a.reference,comparison=name,delta=float(diff.mean()),ci_low=lo,ci_high=hi,method=method,same_split_hash=sp==ss))
    for name,rs in [('metrics',rows),('groups',groups),('topk',ks),('gate',gates),('paired_bootstrap',paired),('curves',curves),('longtail',tails)]:write(a.output_dir/(name+'.csv'),rs)
    def save(fig,name):
        fig.tight_layout();fig.savefig(a.output_dir/(name+'.png'),dpi=220);fig.savefig(a.output_dir/(name+'.pdf'));plt.close(fig)
    if rows:
        r=sorted(rows,key=lambda x:x['f1']);fig,ax=plt.subplots(figsize=(8,max(3,len(r)*.3)));ax.barh([x['run'] for x in r],[x['f1'] for x in r]);ax.set_xlabel('Macro F1@5');save(fig,'model_comparison')
    if gates:
        r=[x for x in gates if x['run']==a.reference]; g=list(dict.fromkeys(x['group'] for x in r)); b=list(dict.fromkeys(x['expert'] for x in r));
        if g and b:
            mat=np.array([[next(x['weight'] for x in r if x['group']==i and x['expert']==j) for j in b] for i in g]);fig,ax=plt.subplots();im=ax.imshow(mat,aspect='auto');ax.set_xticks(range(len(b)),b);ax.set_yticks(range(len(g)),g);fig.colorbar(im);save(fig,'gate_heatmap')
    seedgroups={}
    for r in rows: seedgroups.setdefault(r['run'].split('_seed')[0],[]).append(r)
    write(a.output_dir/'seed_summary.csv',[dict(model=k,n=len(v),mean=float(np.mean([x['f1'] for x in v])),std=float(np.std([x['f1'] for x in v],ddof=1))) for k,v in seedgroups.items() if len(v)>1])
    if any(r['run'].startswith('fewshot_') for r in rows):
        fig,ax=plt.subplots()
        for label,full in [('transfer','D2'),('scratch','no_transfer')]:
            r=sorted([x for x in rows if x['run'].startswith('fewshot_') and x['run'].endswith(label) or x['run']==full],key=lambda x:x['fit_fraction']); ax.plot([x['fit_fraction'] for x in r],[x['f1'] for x in r],marker='o',label=label)
        ax.set_xlabel('Target fit fraction');ax.set_ylabel('F1@5');ax.legend();save(fig,'fewshot')
    if curves:
        fig,ax=plt.subplots();
        for n in [a.reference,'no_transfer','no_moe']:
            r=[x for x in curves if x['run']==n and 'val_f1' in x];
            if r:ax.plot([x['epoch'] for x in r],[x['val_f1'] for x in r],label=n)
        ax.set_xlabel('Epoch');ax.set_ylabel('Calibration F1');ax.legend();save(fig,'convergence')
    print(f'Analyzed {len(rows)} runs; outputs: {a.output_dir}')
if __name__=='__main__':main()
