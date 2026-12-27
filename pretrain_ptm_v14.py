"""Full PTM training, fixed epochs, isolated research checkpoint (no contest inference)."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from data_v7 import load_data, load_name_vectors, read_csv, integer, id_list, pad_symptoms, make_labels
from stats_v7 import Store
from models_v7 import Cross
from models_v14 import ResidualMoE
from torch.nn import functional as F
from data_v7 import split_ids, symptom_key
from transfer_v10 import norm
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
    ids=sorted(y)
    if a.exclude_target_data:
        tf,ty,tt,th,ts=load_data(a.exclude_target_data)
        forbidden={tuple(sorted(norm(ts[i]) for i in tf[u])) for u in ty}
        ids=[u for u in ids if tuple(sorted(norm(s[i]) for i in f[u])) not in forbidden]
    ids=sorted(np.random.default_rng(a.seed+42).permutation(ids)[:int(len(ids)*a.fraction)].tolist())
    if len(ids)<a.folds: raise ValueError('too few source records')
    val=[]
    if a.validation: ids,val=split_ids(ids,f,y,{},'duplicate',.1,a.seed)
    rng=np.random.default_rng(a.seed)
    # OOF features are cross-fitted training inputs, not a validation set.
    st=Store(f,y,ids,len(s),len(h),sv.numpy(),a.folds,a.seed,'duplicate',0.,True)
    m=(Cross(sv,hv,a.dim,a.dropout,1,1.,a) if a.arch=="cross" else ResidualMoE(sv,hv,a)).to(a.device)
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
            if a.mask_weight or a.reverse_weight or a.contrast_weight:
                mask=x.ne(0).unsqueeze(-1); se=(m.senc(torch.cat([m.sid(x),m.sv[x]],-1))*mask).sum(1)/mask.sum(1).clamp_min(1)
                he=m.henc(torch.cat([m.hid.weight,m.hv],-1)); pooled=t@he/t.sum(1,keepdim=True).clamp_min(1)
                if a.mask_weight:
                    hidden=(torch.rand_like(t)<.3)&t.bool(); observed=t*(~hidden); context=observed@he/observed.sum(1,keepdim=True).clamp_min(1); logits=F.normalize(se+context,dim=-1)@F.normalize(he,dim=-1).T*5
                    active=hidden.any(1); valid=(~observed.bool())&active[:,None]; loss=loss+a.mask_weight*(F.binary_cross_entropy_with_logits(logits,hidden.float(),reduction='none')*valid).sum()/valid.sum().clamp_min(1)
                if a.reverse_weight:
                    all_s=m.senc(torch.cat([m.sid.weight[1:],m.sv[1:]],-1)); sy=torch.zeros((len(b),len(s)),device=a.device); sy.scatter_(1,(x-1).clamp_min(0),mask.squeeze(-1).float()); sy[:,0]=(x==1).any(1).float(); loss=loss+a.reverse_weight*F.binary_cross_entropy_with_logits(F.normalize(pooled,dim=-1)@F.normalize(all_s,dim=-1).T*5,sy)
                if a.contrast_weight:
                    logits=F.normalize(se,dim=-1)@F.normalize(pooled,dim=-1).T/.2; positive=torch.tensor([[symptom_key(f,u)==symptom_key(f,v) for v in b] for u in b],device=a.device); target=positive.float()/positive.sum(1,keepdim=True); loss=loss-a.contrast_weight*(target*F.log_softmax(logits,dim=1)).sum(1).mean()
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.); opt.step()
            with torch.no_grad():
                for k,v in m.named_parameters(): ema[k].lerp_(v.detach(),1-a.ema)
            total+=float(loss.detach())*len(b); seen+=len(b)
        row=dict(epoch=ep,records=seen,loss=total/seen,lr=opt.param_groups[0]['lr'],seconds=time.perf_counter()-start)
        state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}; state.update({k:v.detach().cpu().clone() for k,v in ema.items()})
        if val:
            backup={k:v.detach().clone() for k,v in m.named_parameters()}; m.load_state_dict(state); m.eval(); fs=[]
            with torch.no_grad():
                for j in range(0,len(val),a.batch_size):
                    b=val[j:j+a.batch_size]; x=m(pad_symptoms(f,b,a.device),torch.from_numpy(st.batch(b,False)).to(a.device)); t=make_labels(b,y,len(h),a.device); fs.extend((2*t.gather(1,x.argsort(descending=True,stable=True)[:,:5]).sum(1)/(5+t.sum(1))).cpu().tolist())
                for k,v in m.named_parameters(): v.copy_(backup[k])
            row['source_val_f1']=float(np.mean(fs))
        hist.append(row); print(json.dumps(row),flush=True); sched.step()
        if ep%a.save_every==0 or ep==a.epochs:
            torch.save(dict(scope=a.scope,herbs=h,symptoms=s,records=len(ids),dim=a.dim,state_dict=state,history=hist,arch=a.arch),a.output_dir/f'epoch_{ep:03d}.pt')
    state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    state.update({k:v.detach().cpu().clone() for k,v in ema.items()})
    return {'scope':a.scope,'herbs':h,'symptoms':s,'records':len(ids),'dim':a.dim,'state_dict':state,'history':hist}


def parser():
    p=argparse.ArgumentParser(); p.add_argument('--ptm-root',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    for k,v in [('epochs',20),('batch-size',64),('dim',32),('folds',5),('seed',2026),('threads',4)]: p.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.001),('dropout',.15),('ema',.995),('rank-weight',.05)]: p.add_argument('--'+k,type=float,default=v)
    p.set_defaults(graph='none',se=False,fibi=False,lhuc=False,ppnet=False,dcn_layers=0,bilinear_rank=8,cross_prior5=True,bce_mode='soft',ranking='soft',rank_warmup=0,tau=1.,tau_min=.1,tau_decay=1.)
    p.add_argument('--mask-weight',type=float,default=0.); p.add_argument('--reverse-weight',type=float,default=0.); p.add_argument('--contrast-weight',type=float,default=0.)
    p.add_argument('--arch',choices=['cross','moe'],default='cross'); p.add_argument('--save-every',type=int,default=5); p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--full',action='store_true'); p.add_argument('--confirm-source-authorized',action='store_true'); p.add_argument('--validation',action='store_true'); p.add_argument('--exclude-target-data',type=Path)
    p.set_defaults(moe_branches='fibi,dcn,deep,prior',moe_width=48,moe_scale=1.,moe_gate='dynamic',stat_input=1,prior_strength=1.)
    return p

if __name__=='__main__':
    a=parser().parse_args()
    if min(a.epochs,a.batch_size,a.dim,a.threads)<1 or a.folds<2 or a.lr<=0 or not 0<=a.ema<1: raise ValueError('invalid training configuration')
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if not 0<a.fraction<=1 or a.save_every<1: raise ValueError('invalid source sampling')
    if a.full and not a.confirm_source_authorized: raise ValueError('full source requires authorization')
    if a.full: f,y,h,s=load_full(a.ptm_root)
    else: f,y,_,h,s=load_data(a.ptm_root/'data')
    a.scope=f'PTM {"full" if a.full else "official train"}; fraction={a.fraction}; validation={a.validation}; target symptom exclusion={bool(a.exclude_target_data)}; authorization user attested={a.confirm_source_authorized}' 
    sv=load_name_vectors(a.ptm_root/'features'/'symptom_bge.npz',s,'symptom_ids','symptom_names'); hv=load_name_vectors(a.ptm_root/'features'/'herb_bge.npz',h,'item_ids','herb_names')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    ck=fit(f,y,h,s,sv,hv,a); torch.save(ck,a.output_dir/'ptm_full_research.pt')
    (a.output_dir/'history.json').write_text(json.dumps(ck['history'],indent=2),encoding='utf-8')
