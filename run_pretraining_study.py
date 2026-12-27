"""Source study: separate held-out source diagnostics from full-source transfer runs."""
import argparse,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--ptm-root',type=Path,default=R.parent/'V11_HerbRec/ptm_research');p.add_argument('--data-dir',type=Path,default=R.parent/'V11_HerbRec/data');p.add_argument('--features-dir',type=Path,default=R.parent/'V11_HerbRec/features');p.add_argument('--output-dir',type=Path,default=R/'source_study');p.add_argument('--device',default='cuda');p.add_argument('--study',choices=['epochs','architecture','fraction','auxiliary','overlap'],default='epochs');p.add_argument('--full',action='store_true');p.add_argument('--confirm-source-authorized',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
if not a.confirm_source_authorized and not a.dry_run: p.error('explicit source authorization required')
def run(script,args):
 cmd=[sys.executable,str(R/script),*map(str,args)];print(subprocess.list2cmdline(cmd),flush=True)
 if not a.dry_run:subprocess.run(cmd,check=True,cwd=R)
plans={'epochs':[('cross50','cross',50,1,[],[5,10,20,30,40,50])],'architecture':[(x,x,20,1,[],[20]) for x in ['cross','moe']],'fraction':[(f'cross_{f}','cross',20,f,[],[20]) for f in [.25,.5,.75,1]],'auxiliary':[('moe_plain','moe',20,1,[],[20]),('moe_mask','moe',20,1,['--mask-weight',.1],[20]),('moe_multi','moe',20,1,['--mask-weight',.1,'--reverse-weight',.05,'--contrast-weight',.05],[20])],'overlap':[('cross_overlap_control','cross',20,1,['--exclude-target-data',a.data_dir.resolve()],[20]),('cross_unfiltered','cross',20,1,[],[20])]}
for name,arch,epochs,frac,extra,eps in plans[a.study]:
 out=a.output_dir.resolve()/name
 args=['--ptm-root',a.ptm_root.resolve(),'--output-dir',out,'--device',a.device,'--arch',arch,'--epochs',epochs,'--fraction',frac,'--save-every',5,*extra]
 if a.full:args+=['--full','--confirm-source-authorized']
 else:args+=['--validation']
 run('pretrain_ptm_v14.py',args)
 for ep in eps:
  run('train_v14.py',['--data-dir',a.data_dir.resolve(),'--features-dir',a.features_dir.resolve(),'--output-dir',a.output_dir.resolve()/'target'/f'{name}_e{ep}','--device',a.device,'--pretrained-checkpoint',out/f'epoch_{ep:03d}.pt','--confirm-source-authorized','--transfer-experts','all' if arch=='moe' else 'none','--honest','--fusion','--fusion-kind','score','--cross-prior5','--batch-size',64,'--ranking','soft','--rank-weight',.05,'--tau',1,'--shared-lr',.0001,'--lr',.0003,'--epochs',20,'--patience',8,'--ema',.995,'--cosine','--epoch-zero'])
