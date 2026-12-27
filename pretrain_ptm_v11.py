"""Full PTM training, fixed epochs, isolated research checkpoint (no contest inference)."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from data_v7 import load_data, load_name_vectors, read_csv, integer, id_list, pad_symptoms, make_labels
from stats_v7 import Store
from models_v7 import Cross
from ranking_v7 import per_loss


def load_full(root):
    f,y,test,h,s=load_data(root/'data')
    truth={}
    for r in read_csv(root/'research_test_truth.csv',['user_id','item_ids']):
        u=integer(r['user_id'])
        if u in truth: raise ValueError('duplicate PTM test truth ID')
        truth[u]=set(id_list(r['item_ids'],len(h)))
    if set(truth)!=set(test) or set(y)&set(truth): raise ValueError('PTM split mismatch')
    if (len(y),len(truth),len(h),len(s))!=(28746,5019,811,390): raise ValueError('expected official PTM catalogue and split')
    y.update(truth)
    return f,y,h,s


def fit(f,y,h,s,sv,hv,a):
    torch.set_num_threads(a.threads); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ids=sorted(y); rng=np.random.default_rng(a.seed)
    # OOF features are cross-fitted training inputs, not a validation set.
    st=Store(f,y,ids,len(s),len(h),sv.numpy(),a.folds,a.seed,'duplicate',0.,True)
    m=Cross(sv,hv,a.dim,a.dropout,1,1.,a).to(a.device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*.05)
    ema={k:v.detach().clone() for k,v in m.named_parameters()}
    hist=[]
    for ep in range(1,a.epochs+1):
        m.train(); start=time.perf_counter(); total=0.; seen=0
        for j in range(0,len(ids),a.batch_size):
            if j==0: order=rng.permutation(ids).tolist()
            b=order[j:j+a.batch_size]; x=pad_symptoms(f,b,a.device); z=torch.from_numpy(st.batch(b,True)).to(a.device); t=make_labels(b,y,len(h),a.device)
            loss=per_loss(m(x,z),t,a,ep).mean()
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.); opt.step()
            with torch.no_grad():
                for k,v in m.named_parameters(): ema[k].lerp_(v.detach(),1-a.ema)
            total+=float(loss.detach())*len(b); seen+=len(b)
        row=dict(epoch=ep,records=seen,loss=total/seen,lr=opt.param_groups[0]['lr'],seconds=time.perf_counter()-start)
        hist.append(row); print(json.dumps(row),flush=True); sched.step()
    state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    state.update({k:v.detach().cpu().clone() for k,v in ema.items()})
    return {'scope':'PTM full-data independent research only; no competition transfer or PTM held-out evaluation','herbs':h,'symptoms':s,'records':len(ids),'dim':a.dim,'state_dict':state,'history':hist}


def parser():
    p=argparse.ArgumentParser(); p.add_argument('--ptm-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    for k,v in [('epochs',20),('batch-size',64),('dim',32),('folds',5),('seed',2026),('threads',4)]: p.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.001),('dropout',.15),('ema',.995),('rank-weight',.05)]: p.add_argument('--'+k,type=float,default=v)
    p.set_defaults(graph='none',se=False,fibi=False,lhuc=False,ppnet=False,dcn_layers=0,bilinear_rank=8,cross_prior5=True,bce_mode='soft',ranking='soft',rank_warmup=0,tau=1.,tau_min=.1,tau_decay=1.)
    return p

if __name__=='__main__':
    a=parser().parse_args()
    if min(a.epochs,a.batch_size,a.dim,a.threads)<1 or a.folds<2 or a.lr<=0 or not 0<=a.ema<1: raise ValueError('invalid training configuration')
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    f,y,h,s=load_full(a.ptm_root)
    sv=load_name_vectors(a.ptm_root/'features'/'symptom_bge.npz',s,'symptom_ids','symptom_names'); hv=load_name_vectors(a.ptm_root/'features'/'herb_bge.npz',h,'item_ids','herb_names')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    ck=fit(f,y,h,s,sv,hv,a); torch.save(ck,a.output_dir/'ptm_full_research.pt')
    (a.output_dir/'history.json').write_text(json.dumps(ck['history'],indent=2),encoding='utf-8')
