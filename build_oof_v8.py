"""Grouped model-level OOF. Every holdout is excluded from training AND checkpoint selection."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from data_v7 import load_data,grouped_chunks,grouped_holdout,duplicate_key
import train_v8 as v7

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base-dir','output-dir'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--data-dir',type=Path,default=v7.ROOT/'data'); p.add_argument('--features-dir',type=Path,default=v7.ROOT/'features')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--threads',type=int,default=4); p.add_argument('--folds',type=int,default=5)
    a=p.parse_args(); base=a.base_dir.resolve(); cfg=json.loads((base/'config.json').read_text(encoding='utf-8')); sp=json.loads((base/'split.json').read_text(encoding='utf-8'))
    if cfg.get('smoke') or cfg.get('fusion') or cfg['experts'].split(',')[-1] not in ('cross','direct','field','unified') or len(set(cfg['experts'].split(','))&{'cross','direct','field','unified'})!=1: raise ValueError('need a single neural anchor (optionally stat), not smoke/fusion')
    f,y,test,herbs,sym=load_data(a.data_dir); fit=sp['fit_ids']; va=sp['val_ids']; cal=sp['calibration_ids'] if sp.get('independent_outer') else []
    if set(fit)&set(va+cal) or not set(fit+va+cal)<=set(y): raise ValueError('invalid source split')
    if cfg['split']=='symptom': key=lambda u:tuple(sorted(f[u]))
    else: key=lambda u:duplicate_key(f,y,u)
    parts=grouped_chunks(fit,key,a.folds,cfg['split_seed']); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('output directory not empty')
    allscores=[]; allids=[]; foldids=[]; meta=[]
    for j,hold in enumerate(parts):
        tr=sorted(set(fit)-set(hold)); inner,sel=grouped_holdout(tr,key,.1,cfg['split_seed']+j+1)
        args=v7.parser().parse_args(['--output-dir',str(out/f'fold_{j}')]); known=set(vars(args)); vars(args).update({k:v for k,v in cfg.items() if k in known})
        vars(args).update(data_dir=a.data_dir.resolve(),features_dir=a.features_dir.resolve(),output_dir=out/f'fold_{j}',device=a.device,threads=a.threads,honest=True,fusion=False,smoke=False,submit=False,refit=False,use_refit=False,predict_from=None,audit_only=False,oof='duplicate' if cfg['split']!='symptom' else 'symptom')
        calls=[]
        def override(pool,*unused):
            if not calls and set(pool)==set(y): calls.append(1); return tr,hold
            if calls==[1] and set(pool)==set(tr): calls.append(2); return inner,sel
            raise RuntimeError('unexpected split invocation')
        old=v7.split_ids; v7.split_ids=override
        try: v7.run(args)
        finally: v7.split_ids=old
        saved=json.loads((args.output_dir/'split.json').read_text()); assert saved['fit_ids']==inner and saved['calibration_ids']==sel and saved['val_ids']==hold
        with np.load(args.output_dir/'val_predictions.npz',allow_pickle=False) as z:
            assert z['user_ids'].tolist()==hold
            allscores.append(z['scores']); allids.extend(hold); foldids.extend([j]*len(hold))
        meta.append(dict(fit_ids=inner,calibration_ids=sel,hold_ids=hold))
    path=out/'oof.npz'; np.savez_compressed(path,user_ids=allids,scores=np.concatenate(allscores),fold_ids=foldids)
    (out/'oof.json').write_text(json.dumps(dict(base_dir=str(base),config=cfg,split=sp,folds=meta,sha256=hashlib.sha256(path.read_bytes()).hexdigest()),ensure_ascii=False),encoding='utf-8'); print(path,flush=True)
if __name__=='__main__': main()
