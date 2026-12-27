"""Explicit experiment plans; no silent reuse of mismatched outputs."""
import argparse,json,subprocess,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def plans():
    base={'experts':'stat,cross','moe-branches':'fibi,dcn,deep,prior','fusion':True,'fusion-kind':'score'}
    no={'pretrained-checkpoint':None,'confirm-source-authorized':False}
    cross={'moe-branches':'none'}
    single={'experts':'cross','fusion':False}
    b=lambda **kw: dict(base,**kw)
    runs={'D2':base,'no_transfer':b(**no),'no_moe':b(**cross),'uniform_gate':b(**{'moe-gate':'uniform'}),'embedding_only':b(**{'transfer-mode':'embedding'}),'shared_only':b(**{'transfer-mode':'shared'}),'no_rank':b(**{'rank-weight':0}),'no_bge':b(**{'no-bge':True}),'no_statistics':b(**single,**{'no-statistics':True}), 'neural_only':b(**single)}
    for mode in ['soft','binary']:
        for rank in [0,.05]: runs[f'loss_{mode}_{rank}']=b(**single,**{'bce-mode':mode,'rank-weight':rank,'fusion-kind':'rank'})
    for n in ['popular','stat','knn','tower','direct','deepfm','field','unified','cross']:
        runs['baseline_'+n]=b(**no,**cross,**{'experts':n,'fusion':False,'fusion-kind':'rank','lr':.001 if n=='tower' else .0003})
    runs['baseline_stat20']=dict(runs['baseline_stat'],**{'stat-scale':20})
    for n,extra in [('dcn',{'dcn-layers':2}),('fibi',{'fibi':True})]: runs['baseline_cross_'+n]=dict(runs['baseline_cross'],**extra)
    for n in base['moe-branches'].split(','): runs['without_'+n]=b(**{'moe-branches':','.join(x for x in base['moe-branches'].split(',') if x!=n)})
    for frac in [.1,.25,.5,.75]:
        runs[f'fewshot_{frac}_transfer']=b(**{'fit-fraction':frac}); runs[f'fewshot_{frac}_scratch']=b(**no,**{'fit-fraction':frac})
    for lr in [.00001,.00005,.0003]: runs[f'shared_lr_{lr}']=b(**{'shared-lr':lr})
    for scale in [.25,.5,2]: runs[f'scale_{scale}']=b(**{'moe-scale':scale})
    for seed in [2027,2028]:
        for name in ['D2','no_transfer','no_moe']: runs[f'{name}_seed{seed}']=dict(runs[name],seed=seed)
    suites={'baseline':[n for n in runs if n.startswith('baseline_')]+['no_transfer','no_moe','D2'],'ablation':['D2','no_transfer','no_moe','uniform_gate','no_bge','no_statistics','neural_only']+[n for n in runs if n.startswith('loss_')],'transfer':['D2','no_transfer','embedding_only','shared_only'],'expert':['D2','no_moe']+[n for n in runs if n.startswith('without_')],'fewshot':['D2','no_transfer']+[n for n in runs if n.startswith('fewshot_')],'sensitivity':['D2']+[n for n in runs if n.startswith(('shared_lr_','scale_'))],'robustness':['D2','no_transfer','no_moe']+[n for n in runs if '_seed' in n]}
    suites['essential']=['baseline_popular','baseline_stat','baseline_stat20','baseline_tower','baseline_deepfm','baseline_cross','baseline_cross_dcn','baseline_cross_fibi','D2','no_transfer','no_moe','uniform_gate','embedding_only','shared_only','no_statistics','no_bge']+[n for n in runs if n.startswith('loss_')]
    suites['all']=list(runs)
    return runs,suites

def main():
    runs,suites=plans(); p=argparse.ArgumentParser(); p.add_argument('--suite',choices=suites,default='essential'); p.add_argument('--only',nargs='+',choices=runs); p.add_argument('--data-dir',type=Path,default=ROOT.parent/'V11_HerbRec/data'); p.add_argument('--features-dir',type=Path,default=ROOT.parent/'V11_HerbRec/features'); p.add_argument('--checkpoint',type=Path,default=ROOT.parent/'V11_HerbRec/ptm_full_v11/ptm_full_research.pt'); p.add_argument('--results-dir',type=Path,default=ROOT/'results'); p.add_argument('--device',default='cuda'); p.add_argument('--resume',action='store_true'); p.add_argument('--dry-run',action='store_true'); p.add_argument('--confirm-source-authorized',action='store_true'); a=p.parse_args()
    for name in a.only or suites[a.suite]:
        out=a.results_dir.resolve()/name
        cfg={'data-dir':a.data_dir.resolve(),'features-dir':a.features_dir.resolve(),'output-dir':out,'device':a.device,'pretrained-checkpoint':a.checkpoint.resolve(),'confirm-source-authorized':a.confirm_source_authorized,'honest':True,'cross-prior5':True,'batch-size':64,'ranking':'soft','rank-weight':.05,'tau':1,'shared-lr':.0001,'lr':.0003,'epochs':20,'patience':8,'ema':.995,'cosine':True,'epoch-zero':True}
        cfg.update(runs[name]); cmd=[sys.executable,str(ROOT/'train_v14.py')]
        for k,v in cfg.items():
            if v is True: cmd+=['--'+k]
            elif v is not None and v is not False: cmd+=['--'+k,str(v)]
        print(subprocess.list2cmdline(cmd),flush=True)
        if a.dry_run: continue
        if cfg['pretrained-checkpoint'] and not a.confirm_source_authorized: raise SystemExit('source authorization flag required')
        from checkpoint_v14 import digest
        signature=hashlib.sha256(json.dumps([cmd,[(str(f),digest(f)) for f in sorted(list(a.data_dir.glob('*.csv'))+list(a.features_dir.glob('*.npz'))+([a.checkpoint] if cfg['pretrained-checkpoint'] else []))]],ensure_ascii=False).encode()).hexdigest()
        if out.exists():
            if a.resume and (out/'run_signature.txt').exists() and (out/'run_signature.txt').read_text()==signature and (out/'val_predictions.npz').exists() and (out/'history.json').exists(): continue
            raise SystemExit(f'Existing incomplete or mismatched run: {out}; rename before rerunning')
        subprocess.run(cmd,check=True,cwd=ROOT); (out/'run_signature.txt').write_text(signature)
if __name__=='__main__': main()
