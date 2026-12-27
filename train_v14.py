"""Robust validation, independent calibration, training and checkpoint-only prediction."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,csv,json,random,time,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from data_v7 import load_data,load_name_vectors,pad_symptoms,make_labels,write_submission
from data_v7 import split_ids,weights,duplicate_key,symptom_key,profile
from stats_v7 import Store
from models_v7 import Cross,Direct,Tower
from models_v14 import ResidualMoE
from baselines_v14 import DeepFM
from models_v9 import KnowledgeFormer
from prepare_knowledge_v9 import load_knowledge, sha
from adaptive_v9 import AdaptiveRetriever
from external_prescriptions_v9 import load as load_external
from graph_v7 import GraphStore
from transfer_v10 import SourceTransfer
from checkpoint_v14 import CheckpointTransfer, vocab_hash
from ranking_v7 import per_loss as metric_loss
ROOT=Path(__file__).resolve().parent

def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def top5(x): return np.argsort(-x,axis=1,kind='stable')[:,:5]
def per_f1(x,y): return 2*np.take_along_axis(y,top5(x),1).sum(1)/(5+y.sum(1))
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-60,60)))

def parser():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=ROOT/'data'); p.add_argument('--features-dir',type=Path,default=ROOT/'features'); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--predict-from',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--split',choices=['random','duplicate','order','symptom','test-like'],default='duplicate'); p.add_argument('--oof',choices=['random','duplicate','symptom'],default='duplicate'); p.add_argument('--experts',default='stat,cross'); p.add_argument('--stat-input',type=int,choices=[0,1],default=1); p.add_argument('--stat-scale',type=int,choices=[5,20],default=5)
    for k,v in [('seed',2026),('split-seed',2026),('folds',5),('epochs',30),('tower-epochs',50),('batch-size',64),('threads',4),('dim',32),('checkpoints',3),('patience',8),('hard-k',20)]: p.add_argument('--'+k,type=int,default=v)
    for k,v in [('val-ratio',.1),('calibration-ratio',.1),('gamma',0.),('stat-gamma',None),('loss-gamma',None),('prior-strength',1.),('lr',.001),('dropout',.15),('rank-weight',.005)]: p.add_argument('--'+k,type=float,default=v)
    for k in ['honest','fusion','audit-only','smoke','submit','refit','use-refit']: p.add_argument('--'+k,action='store_true')
    p.add_argument('--graph',choices=['none','semantic','light','multi','hyper'],default='none')
    p.add_argument('--graph-layers',type=int,default=2); p.add_argument('--graph-dropout',type=float,default=.15); p.add_argument('--graph-gamma',type=float,default=0.)
    p.add_argument('--semantic-k',type=int,default=10); p.add_argument('--semantic-edges',action='store_true')
    p.add_argument('--bilinear-rank',type=int,default=8); p.add_argument('--dcn-layers',type=int,default=0)
    for k in ['se','lhuc','ppnet','fibi','matching']: p.add_argument('--'+k,action='store_true')
    p.add_argument('--ranking',choices=['legacy','none','lambda','multi','boundary','soft'],default='legacy')
    p.add_argument('--bce-mode',choices=['soft','binary','weighted','regression'],default='soft')
    p.add_argument('--rank-warmup',type=int,default=0); p.add_argument('--rank-margin',type=float,default=.1)
    p.add_argument('--tau',type=float,default=.5); p.add_argument('--tau-min',type=float,default=.1); p.add_argument('--tau-decay',type=float,default=1.)
    p.add_argument("--heads",type=int,default=4); p.add_argument("--field-layers",type=int,default=1); p.add_argument("--set-layers",type=int,default=1); p.add_argument("--candidate-chunk",type=int,default=128)
    p.add_argument("--field-qkv",action="store_true"); p.add_argument("--field-gate",action="store_true"); p.add_argument("--dynamic-prior",action="store_true")
    p.add_argument("--retrieval-weight",type=float,default=.2); p.add_argument("--fusion-kind",choices=["rank","score"],default="rank")
    p.add_argument("--knowledge-file",type=Path); p.add_argument("--fusion-grid",type=int,default=10)
    p.add_argument("--weight-decay",type=float,default=1e-4); p.add_argument("--ema",type=float,default=0.); p.add_argument("--cosine",action="store_true")
    p.add_argument("--external-prescriptions",type=Path); p.add_argument("--external-epochs",type=int,default=0); p.add_argument("--external-lr",type=float,default=0.0005)
    p.add_argument("--source-data",type=Path); p.add_argument("--pretrain-epochs",type=int,default=3); p.add_argument("--pretrain-lr",type=float,default=.001); p.add_argument("--shared-lr",type=float,default=.0001)
    p.add_argument("--cross-prior5",action="store_true")
    p.add_argument("--pretrained-checkpoint",type=Path)
    p.add_argument("--transfer-mode",choices=["shared","embedding","full"],default="full")
    p.add_argument("--confirm-source-authorized",action="store_true")
    p.add_argument("--moe-branches",default="fibi,dcn,deep,prior")
    p.add_argument("--moe-width",type=int,default=48)
    p.add_argument("--moe-scale",type=float,default=1.)
    p.add_argument("--moe-gate",choices=["dynamic","uniform"],default="dynamic")
    p.add_argument('--fit-fraction',type=float,default=1.)
    p.add_argument('--no-bge',action='store_true'); p.add_argument('--no-statistics',action='store_true')
    p.add_argument('--transfer-experts',choices=['none','all','interaction'],default='none')
    p.add_argument('--epoch-zero',action='store_true')
    return p

def run(a):
    if not 0<a.fit_fraction<=1: raise ValueError("invalid fit fraction")
    source=a.predict_from
    supplied_knowledge=a.knowledge_file
    supplied_external=a.external_prescriptions
    if source:
        saved=json.loads((source/'config.json').read_text(encoding='utf-8')); keep={k:getattr(a,k) for k in ('device','threads','output_dir','data_dir','features_dir','predict_from','use_refit')}; vars(a).update(saved); vars(a).update(keep)
        if supplied_knowledge is not None: a.knowledge_file=supplied_knowledge
        if supplied_external is not None: a.external_prescriptions=supplied_external
        if 'moe_branches' not in saved: raise ValueError('use V12 for V12 checkpoints')
        if saved.get('smoke'): raise ValueError('smoke checkpoints cannot generate formal submissions')
        a.submit=True; a.refit=False; a.audit_only=False; a.smoke=False
    if not 1<=a.fusion_grid<=20 or not 0<=a.ema<1 or a.weight_decay<0: raise ValueError('invalid V9 parameters')
    if a.rank_warmup<0 or a.rank_margin<0 or not 0<a.tau_min<=a.tau or not 0<a.tau_decay<=1: raise ValueError('invalid ranking configuration')
    names=a.experts.split(','); allowed={'deepfm','popular','stat','cross','tower','direct','diffusion','field','unified','adaptive','knn'}
    if a.no_statistics and set(names)-{'cross','direct','tower'}: raise ValueError('no-statistics requires neural-only experts')
    if 'popular' in names and (a.submit or source): raise ValueError('popular is research-only')
    branches=a.moe_branches.split(',')
    if branches!=['none'] and (not set(branches)<={'fibi','dcn','deep','prior'} or len(set(branches))!=len(branches) or a.moe_width<4 or a.moe_scale<=0 or set(names)-{'stat','cross'} or 'cross' not in names or not a.stat_input or a.graph!='none' or any((a.se,a.lhuc,a.ppnet,a.fibi,a.dcn_layers))): raise ValueError('MoE requires plain stat,cross with stats; invalid branches or width')
    new_names={'field','unified'}
    if new_names&set(names):
        if min(a.heads,a.field_layers,a.set_layers,a.candidate_chunk)<1 or a.dim%a.heads or a.retrieval_weight<0 or not a.stat_input: raise ValueError('invalid Transformer configuration')
        if a.graph!='none': raise ValueError('new Transformer experts do not support graph options')
    if a.fusion_kind=='score' and ('tower' in names or a.bce_mode not in ('soft','regression')): raise ValueError('score fusion requires comparable soft targets')
    if len(set(names))!=len(names) or not set(names)<=allowed or not names: raise ValueError('invalid experts')
    if not 0<=a.graph_gamma<=1 or not 0<=a.graph_dropout<1 or min(a.graph_layers,a.semantic_k,a.bilinear_rank)<1 or a.dcn_layers<0: raise ValueError('invalid graph parameters')
    if (a.fibi or a.dcn_layers) and 'cross' not in names: raise ValueError('FiBiNET/DCN require cross expert')
    if a.matching and 'direct' not in names: raise ValueError('matching requires direct expert')
    if a.stat_gamma is None: a.stat_gamma=a.gamma
    if a.loss_gamma is None: a.loss_gamma=a.gamma
    if not 0<=a.stat_gamma<=1 or not 0<=a.loss_gamma<=1 or not 0<=a.gamma<=1 or not 0<=a.prior_strength<=1 or not 0<a.val_ratio<1 or not 0<a.calibration_ratio<1 or min(a.epochs,a.tower_epochs,a.batch_size,a.threads,a.dim,a.checkpoints,a.patience,a.hard_k)<1 or a.folds<2 or a.lr<=0 or a.rank_weight<0: raise ValueError('invalid parameters')
    if a.refit and not a.submit: raise ValueError('--refit requires --submit')
    if a.use_refit and not source: raise ValueError('--use-refit requires --predict-from')
    if a.smoke and a.submit: raise ValueError('--smoke cannot generate a formal submission')
    if a.fusion and not a.honest: raise ValueError('--fusion requires --honest')
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    out=a.output_dir
    if out.exists() and any(out.iterdir()): raise FileExistsError('output directory not empty')
    out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(a.threads); torch.use_deterministic_algorithms(True)
    def seed(): random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    seed(); f,y,test,herbs,symptoms=load_data(a.data_dir); nh=len(herbs); ns=len(symptoms)
    sv=load_name_vectors(a.features_dir/'symptom_bge.npz',symptoms,'symptom_ids','symptom_names'); hv=load_name_vectors(a.features_dir/'herb_bge.npz',herbs,'item_ids','herb_names')
    if a.no_bge: sv=torch.zeros_like(sv); hv=torch.zeros_like(hv)
    target_vocab_sha256=vocab_hash(herbs,symptoms)
    if source and saved.get('target_vocab_sha256')!=target_vocab_sha256: raise ValueError('target vocabulary mismatch or not a V12 checkpoint')
    a.target_vocab_sha256=target_vocab_sha256
    transfer=None
    if a.pretrained_checkpoint and not source:
        if not a.confirm_source_authorized: raise ValueError('confirm independent authorized source with --confirm-source-authorized')
        if a.source_data or a.external_prescriptions: raise ValueError('choose only one source initialization')
        if not a.honest or a.split not in ('duplicate','symptom') or a.oof!='duplicate' or set(names)-{'stat','cross'} or 'cross' not in names or a.graph!='none' or not a.stat_input or not a.cross_prior5 or a.prior_strength!=1 or any((a.se,a.lhuc,a.ppnet,a.fibi,a.dcn_layers)) or a.shared_lr<=0:
            raise ValueError('V11 checkpoint requires plain Cross, Stat5 prior, honest duplicate/symptom split, duplicate OOF')
        transfer=CheckpointTransfer(a.pretrained_checkpoint,herbs,symptoms,out,a)
        a.pretrained_sha256=transfer.report['checkpoint_sha256']
    if a.source_data and not source:
        if not a.honest or a.split not in ("duplicate","symptom") or a.oof!="duplicate" or a.graph!="none" or not a.stat_input or any((a.se,a.lhuc,a.ppnet,a.fibi,a.dcn_layers,a.external_prescriptions)) or set(names)-{"stat","cross"} or "cross" not in names:
            raise ValueError("V10 transfer requires honest duplicate/symptom split, duplicate OOF, plain stat,cross")
        if a.pretrain_epochs<1 or min(a.pretrain_lr,a.shared_lr)<=0: raise ValueError("invalid transfer parameters")
        transfer=SourceTransfer(a.source_data,herbs,symptoms,out)
    knowledge=None
    if a.knowledge_file:
        a.knowledge_file=Path(a.knowledge_file).resolve()
        knowledge=load_knowledge(a.knowledge_file,symptoms,herbs)
        if source and saved.get("knowledge_sha256")!=sha(a.knowledge_file): raise ValueError("knowledge file hash mismatch")
        if not new_names&set(names): raise ValueError("knowledge requires field or unified expert")
        a.knowledge_sha256=sha(a.knowledge_file)
    elif source and saved.get("knowledge_sha256"): raise ValueError("checkpoint requires knowledge file")
    external=None
    if a.external_epochs<0 or a.external_lr<=0 or bool(a.external_epochs)!=bool(a.external_prescriptions): raise ValueError("external epochs and file required together")
    if a.external_prescriptions:
        a.external_prescriptions=Path(a.external_prescriptions).resolve()
        if source and saved.get("external_sha256")!=sha(a.external_prescriptions): raise ValueError("external prescription hash mismatch")
        a.external_sha256=sha(a.external_prescriptions)
        external=load_external(a.external_prescriptions,symptoms,herbs)
        if not new_names&set(names): raise ValueError("external pretraining requires field or unified")
    allids=sorted(y); testids=sorted(test)
    if source:
        sp=json.loads((source/'split.json').read_text()); tr,fit,cal,va=[sp[k] for k in ('train_ids','fit_ids','calibration_ids','val_ids')]
    else:
        pool=allids if not a.smoke else sorted(np.random.default_rng(a.seed).choice(allids,320,replace=False).tolist())
        tr,va=split_ids(pool,f,y,test,a.split,a.val_ratio,a.split_seed)
        fit,cal=split_ids(tr,f,y,test,a.split,a.calibration_ratio,a.split_seed+1) if a.honest else (tr,va)
    if not source and a.fit_fraction<1:
        if a.refit: raise ValueError('fewshot refit not supported')
        fit=sorted(np.random.default_rng(a.split_seed+42).permutation(fit)[:max(a.folds,int(len(fit)*a.fit_fraction))].tolist())
    assert not set(fit)&set(va)
    if not set(fit+cal+va)<=set(y): raise ValueError('saved split contains IDs outside labeled data')
    if a.honest: assert not set(fit)&set(cal) and not set(cal)&set(va)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}; dump(out/'config.json',config)
    config['split_sha256']=hashlib.sha256(json.dumps([tr,fit,cal,va],separators=(',',':')).encode()).hexdigest()
    dump(out/'config.json',config)
    dump(out/'effective_config.json', {n:({'graph':a.graph,'se':a.se,'lhuc':a.lhuc,'ppnet':a.ppnet,**({'stat_input':a.stat_input,'prior_strength':a.prior_strength,'fibi':a.fibi,'dcn_layers':a.dcn_layers} if n=='cross' else {'matching':a.matching})} if n in ('cross','direct') else {}) for n in names})
    if new_names&set(names):
        effective=json.loads((out/'effective_config.json').read_text(encoding='utf-8'))
        for name in new_names&set(names):
            effective[name]={k:getattr(a,k) for k in ('dim','heads','field_layers','set_layers','candidate_chunk','field_qkv','field_gate','dynamic_prior','prior_strength','retrieval_weight','dropout')}
            effective[name]['set_encoder']=name=='unified'
            effective[name]['retrieval_auxiliary']=name=='unified' and a.retrieval_weight>0
        dump(out/'effective_config.json',effective)
    dump(out/'split.json',{'train_ids':tr,'fit_ids':fit,'calibration_ids':cal,'val_ids':va,'independent_outer':a.honest})
    def audit(ids,query):
        keys={duplicate_key(f,y,u) for u in ids}; sk={symptom_key(f,u) for u in ids}
        return {'n_fit':len(ids),'n_query':len(query),'duplicate_overlap':sum(duplicate_key(f,y,u) in keys for u in query) if all(u in y for u in query) else None,'symptom_overlap':sum(symptom_key(f,u) in sk for u in query),'profile':profile(f,ids,query).tolist()}
    report={'profile_fields':['single','two','three_plus','unseen','support_1_5','support_6_20','support_gt20'],'outer':audit(fit,va),'test':audit(fit,testids),'full_train_test':audit(allids,testids),'unique_prescriptions':len({duplicate_key(f,y,u) for u in allids})}
    if a.audit_only:
        for mode in ('random','duplicate','order','symptom','test-like'):
            t,v=split_ids(allids,f,y,test,mode,a.val_ratio,a.split_seed); report[mode]=audit(t,v)
        dump(out/'audit.json',report); print(json.dumps(report,indent=2)); return
    dump(out/'audit.json',report); print('audit',json.dumps(report['outer']),flush=True)
    need_oof=bool(new_names&set(names)) or ('cross' in names and (a.stat_input or a.prior_strength)); need_stats=bool({'stat','adaptive','knn'}&set(names)) or need_oof
    def make_store(ids,oof): return Store(f,y,ids,ns,nh,sv.numpy(),a.folds,a.split_seed,a.oof,a.stat_gamma,oof) if need_stats else None
    need_graph=a.graph!='none' and bool({'cross','direct'}&set(names))
    def make_graph(ids,training): return GraphStore(f,y,ids,sv,hv,a,training and need_graph) if need_graph or 'diffusion' in names else None
    gs=None
    def batches(ids,bs):
        for i in range(0,len(ids),bs): yield ids[i:i+bs]
    def targets(ids): return make_labels(ids,y,nh,'cpu').numpy()
    def model(name):
        if name in new_names: return KnowledgeFormer(sv,hv,a,unified=name=='unified',knowledge=knowledge).to(a.device)
        if name=='cross': return (Cross(sv,hv,a.dim,a.dropout,a.stat_input,a.prior_strength,a) if a.moe_branches=='none' else ResidualMoE(sv,hv,a)).to(a.device)
        if name=='deepfm': return DeepFM(sv,hv,a).to(a.device)
        if name=='direct': return Direct(sv,hv,a.dropout,a).to(a.device)
        return Tower(sv,hv,a.dim).to(a.device)
    def forward(m,name,b,st,training):
        x=pad_symptoms(f,b,a.device); z=torch.from_numpy(st.batch(b,training)).to(a.device) if name in ({'cross'}|new_names) and need_oof else None
        if a.no_statistics and z is not None: z=torch.zeros_like(z); z[...,11]=.5; z[...,21]=.5
        if name in ('cross','direct') and need_graph:
            chunks=[]; order=[]
            for ix,adj in gs.groups(b,training):
                chunks.append(m(x[ix],z[ix] if z is not None else None,adj)); order.extend(ix)
            return torch.cat(chunks)[np.argsort(order).tolist()]
        return m(x,z)
    @torch.inference_mode()
    def predict(m,name,ids,st):
        m.eval(); x=np.concatenate([forward(m,name,b,st,False).cpu().numpy() for b in batches(ids,a.batch_size)])
        if not np.isfinite(x).all(): raise ValueError('nonfinite prediction')
        return sigmoid(x)
    def predict_states(name,states,ids,st):
        m=model(name); total=None
        for ep,state in states:
            m.load_state_dict(state); x=predict(m,name,ids,st); total=x if total is None else total+x
        return total/len(states)
    def per_loss(x,t,name,epoch):
        if name=='tower': return F.binary_cross_entropy_with_logits(x,t,reduction='none').mean(1)
        return metric_loss(x,t,a,epoch)
    def train(name,ids,st,selection=None,fixed=None):
        seed(); m=model(name); bs=256 if name=='tower' else a.batch_size
        opt=torch.optim.Adam(m.parameters(),lr=a.lr) if name=='tower' else torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=a.weight_decay)
        if transfer is not None and name=="cross":
            shared=set(transfer.pretrain(m,f,y,ids,sv,hv,a))
            if shared: opt=torch.optim.AdamW([{"params":[p for k,p in m.named_parameters() if k in shared],"lr":a.shared_lr},{"params":[p for k,p in m.named_parameters() if k not in shared],"lr":a.lr}],weight_decay=a.weight_decay)
        if external is not None and name in new_names:
            ef,ey=external; ext_rng=np.random.default_rng(a.seed+101); ext_opt=torch.optim.AdamW(m.parameters(),lr=a.external_lr,weight_decay=a.weight_decay)
            known={duplicate_key(f,y,u) for u in ids}; ext_ids=[u for u in ef if duplicate_key(ef,ey,u) not in known]
            for ext_ep in range(1,a.external_epochs+1):
                m.train(); total_ext=0.
                for b in batches(ext_rng.permutation(ext_ids).tolist(),bs):
                    sx=pad_symptoms(ef,b,a.device); stx=torch.from_numpy(np.stack([st.full.transform(ef[u]) for u in b])).to(a.device)
                    t=make_labels(b,ey,nh,a.device); rt=t*6/(5+t.sum(1,keepdim=True)); z=m(sx,stx); loss=F.binary_cross_entropy_with_logits(z,rt)
                    if name=="unified" and a.retrieval_weight: loss=loss+a.retrieval_weight*F.binary_cross_entropy_with_logits(m.aux_logits,rt)
                    if not torch.isfinite(loss): raise RuntimeError("nonfinite external loss")
                    ext_opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.); ext_opt.step(); total_ext+=float(loss.detach())*len(b)
                print(name,json.dumps({"external_epoch":ext_ep,"records":len(ext_ids),"loss":total_ext/max(1,len(ext_ids))}),flush=True)
        rng=np.random.default_rng(a.seed); ws=weights(f,y,ids,a.loss_gamma); avg=sum(ws.values())/len(ids); hist=[]; states=[]; best=-1.; best_ep=0
        n=max(fixed) if fixed else (a.tower_epochs if name=='tower' else a.epochs); n=1 if a.smoke else n; target=targets(selection) if selection else None
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.tower_epochs if name=="tower" else a.epochs,eta_min=a.lr*.05) if a.cosine else None
        ema={k:v.detach().clone() for k,v in m.named_parameters()} if a.ema else None
        if a.epoch_zero and selection: dump(out/(name+'_epoch0.json'),{'f1':float(per_f1(predict(m,name,selection,st),target).mean())})
        for ep in range(1,n+1):
            m.train(); loss_sum=0.; start=time.perf_counter()
            if a.device=='cuda': torch.cuda.reset_peak_memory_stats()
            for b in batches(rng.permutation(ids).tolist(),bs):
                x=forward(m,name,b,st,True); t=make_labels(b,y,nh,a.device); w=torch.tensor([ws[u]/avg for u in b],dtype=x.dtype,device=a.device); loss=(per_loss(x,t,name,ep)*w).mean()
                if name=='unified' and a.retrieval_weight:
                    rt=t*6/(5+t.sum(1,keepdim=True)); loss=loss+a.retrieval_weight*(F.binary_cross_entropy_with_logits(m.aux_logits,rt,reduction='none').mean(1)*w).mean()
                if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
                opt.zero_grad(set_to_none=True); loss.backward()
                if name!='tower': torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step(); loss_sum+=float(loss.detach())*len(b)
                if ema is not None:
                    with torch.no_grad():
                        for k,v in m.named_parameters(): ema[k].lerp_(v.detach(),1-a.ema)
            backup=None
            if ema is not None:
                with torch.no_grad():
                    backup={k:v.detach().clone() for k,v in m.named_parameters()}
                    for k,v in m.named_parameters(): v.copy_(ema[k])
            row={'epoch':ep,'loss':loss_sum/len(ids),'ranking':a.ranking if name!='tower' and ep>a.rank_warmup and a.rank_weight else 'none'}
            if row['ranking']=='soft': row['tau']=max(a.tau_min,a.tau*a.tau_decay**max(0,ep-a.rank_warmup-1))
            if selection:
                score=float(per_f1(predict(m,name,selection,st),target).mean()); row['val_f1']=score
                if score>best: best,best_ep=score,ep
                if len(states)<(1 if name=='tower' else a.checkpoints) or score>states[-1][0]:
                    states.append((score,ep,{k:v.detach().cpu().clone() for k,v in m.state_dict().items()})); states.sort(key=lambda x:(-x[0],x[1])); states=states[:(1 if name=='tower' else a.checkpoints)]
            elif ep in fixed: states.append((0.,ep,{k:v.detach().cpu().clone() for k,v in m.state_dict().items()}))
            row['seconds']=time.perf_counter()-start; row['parameters']=sum(p.numel() for p in m.parameters() if p.requires_grad); row['peak_cuda_mb']=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None
            if backup is not None:
                with torch.no_grad():
                    for k,v in m.named_parameters(): v.copy_(backup[k])
            if scheduler: scheduler.step()
            hist.append(row); print(name,json.dumps(row),flush=True)
            if selection and name!='tower' and ep-max(best_ep,a.rank_warmup)>=a.patience: break
        return [(ep,s) for _,ep,s in states],hist
    def expert_scores(ids,st,states):
        e={}
        retrieval=AdaptiveRetriever(st.full,sv.numpy()) if {"adaptive","knn"}&set(names) else None
        for name in names:
            if name=='popular':
                freq=np.bincount([h for u in fit for h in y[u]],minlength=nh)/len(fit); e[name]=np.broadcast_to(freq,(len(ids),nh)).copy()
            elif name in ('adaptive','knn'): e[name]=np.stack([retrieval.query(f[u])[int(name=='knn')] for u in ids])
            elif name=='diffusion': e[name]=gs.diffuse(ids)
            elif name=='stat':
                z=np.concatenate([st.batch(b)[:,:,[11,21]] for b in batches(ids,a.batch_size)]); e['stat5']=z[...,0]; e['stat20']=z[...,1]
            else: e[name]=predict_states(name,states[name],ids,st)
        return e
    def normalize(e):
        # Per-record percentile ranks: robust to BCE vs soft-label score scales.
        if a.fusion_kind=="score": return e
        result={}
        for k,x in e.items():
            order=np.argsort(-x,axis=1,kind='stable'); ranks=np.empty_like(x); np.put_along_axis(ranks,order,np.broadcast_to(np.arange(nh,dtype=np.float32),(len(x),nh)),axis=1); result[k]=1-ranks/(nh-1)
        return result
    def mix(e,rules):
        if len(rules)==1: return e[next(iter(rules))]
        e=normalize(e); return sum(e[k]*w for k,w in rules.items())
    def select(e,ids):
        target=targets(ids); best=-1; rule=None
        # Without fusion use the first trained expert (or stat5 for pure statistics).
        if not a.fusion: return {next((n for n in names if n!='stat'),f'stat{a.stat_scale}'):1.}
        candidates=[{k:1.} for k in e]
        if a.fusion:
            from itertools import combinations
            for k,j in combinations(e,2):
                for w in (.25,.5,.75): candidates.append({k:w,j:1-w})
            candidates.append({k:1/len(e) for k in e})
            from itertools import combinations
            g=a.fusion_grid
            for keys in combinations([k for k in e if k in ('cross','field','unified','direct','tower')],3):
                for i in range(g+1):
                    for j in range(g-i+1):
                        candidates.append({k:v/g for k,v in zip(keys,(i,j,g-i-j)) if v})
            for k,j in combinations(e,2):
                for i in range(1,g): candidates.append({k:i/g,j:1-i/g})
        normalized=normalize(e)
        for r in candidates:
            prediction=e[next(iter(r))] if len(r)==1 else sum(normalized[k]*w for k,w in r.items())
            score=float(per_f1(prediction,target).mean())
            if score>best: best=score; rule=r
        return rule
    if source:
        checkpoint=torch.load(source/('refit.pt' if a.use_refit else 'checkpoints.pt'),map_location='cpu',weights_only=True); states=checkpoint['states']; rules=checkpoint['rules']; used=checkpoint['fit_ids']; st=make_store(used,False); gs=make_graph(used,False)
        if not checkpoint.get('refit',False):
            score=float(per_f1(mix(expert_scores(va,st,states),rules),targets(va)).mean()); expected=checkpoint['val_f1']; print('reproduced',score,'expected',expected,flush=True)
            if abs(score-expected)>1e-5: raise RuntimeError('validation reproduction failed')
        et=expert_scores(testids,st,states); final=mix(et,rules); write_submission(out/'submission.csv',dict(zip(testids,top5(final).tolist()))); np.savez_compressed(out/'test_predictions.npz',user_ids=testids,scores=final,**{k+'_scores':x for k,x in et.items()}); print('submission saved:',out/'submission.csv',flush=True); return
    st=make_store(fit,need_oof); gs=make_graph(fit,True); states={}; histories={}
    for name in names:
        if name not in ('popular','stat','diffusion','adaptive','knn'): states[name],histories[name]=train(name,fit,st,cal)
    ec=expert_scores(cal,st,states); np.savez_compressed(out/"cal_predictions.npz",user_ids=cal,targets=targets(cal),**{k+"_scores":x for k,x in ec.items()}); rules=select(ec,cal); ev=expert_scores(va,st,states) if a.honest else ec; target=targets(va); final=mix(ev,rules); fs=per_f1(final,target); raw=Counter(symptom_key(f,u) for u in fit); support=np.array([raw[symptom_key(f,u)] for u in va]); length=np.array([len(f[u]) for u in va]); dkeys={duplicate_key(f,y,u) for u in fit}; dup=np.array([duplicate_key(f,y,u) in dkeys for u in va]); rank=top5(final)
    if 'cross' in states and a.moe_branches!='none':
        m=model('cross'); gates=[]; residuals=[]
        for ep,state in states['cross']:
            m.load_state_dict(state); m.eval(); g=[]; r=[]
            with torch.inference_mode():
                for b in batches(va,a.batch_size):
                    forward(m,'cross',b,st,False); g.append(m.last_gate.cpu().numpy()); r.append(m.last_residual.cpu().numpy())
            gates.append(np.concatenate(g)); residuals.append(np.concatenate(r))
        np.savez_compressed(out/'gate_predictions.npz',user_ids=va,branches=a.moe_branches.split(','),gate=np.mean(gates,0),weighted_abs_residual=np.mean(residuals,0))
    np.savez_compressed(out/'analysis_metadata.npz',user_ids=va,symptom_key=np.array([str(symptom_key(f,u)) for u in va]),herb_frequency=np.bincount([h for u in fit for h in y[u]],minlength=nh))
    metrics={}; masks={'all':np.ones(len(va),bool),'duplicate':dup,'nonduplicate':~dup,'single':length==1,'multi':length>1,'unseen':support==0,'support_1_5':(support>=1)&(support<=5),'support_6_20':(support>=6)&(support<=20),'support_gt20':support>20}
    for k,mask in masks.items(): metrics[k]={'n':int(mask.sum()),'f1':float(fs[mask].mean()) if mask.any() else None,'expert_f1':{n:float(per_f1(x[mask],target[mask]).mean()) if mask.any() else None for n,x in ev.items()}}
    dump(out/'group_metrics.json',metrics); dump(out/'fusion_weights.json',rules); np.savez_compressed(out/'val_predictions.npz',user_ids=va,targets=target,scores=final,support=support,symptom_count=length,duplicate=dup,**{k+'_scores':x for k,x in ev.items()})
    with (out/'val_details.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream); w.writerow(['user_id','symptom_count','support','duplicate','truth_count','hits','f1','item_ids'])
        for i,u in enumerate(va): w.writerow([u,length[i],support[i],int(dup[i]),int(target[i].sum()),int(target[i,rank[i]].sum()),float(fs[i]),json.dumps(rank[i].tolist())])
    summary={'final_val_f1':float(fs.mean()),'expert_val_f1':metrics['all']['expert_f1'],'checkpoint_epochs':{k:[ep for ep,_ in v] for k,v in states.items()},'independent_outer':a.honest,'source_independence_verified':False if a.pretrained_checkpoint else None,'validation':histories,'best_single_selection_f1':{k:max(r['val_f1'] for r in v) for k,v in histories.items()},'fusion':rules}; dump(out/'history.json',summary)
    checkpoint={'states':states,'rules':rules,'fit_ids':fit,'val_f1':summary['final_val_f1'],'refit':False}; torch.save(checkpoint,out/'checkpoints.pt')
    if a.submit and not a.smoke:
        if a.refit:
            del st,gs; st=make_store(allids,need_oof); gs=make_graph(allids,True)
            refit_histories={}
            for name in states: states[name],refit_histories[name]=train(name,allids,st,fixed=[ep for ep,_ in states[name]])
            dump(out/"refit_history.json",refit_histories)
            torch.save({'states':states,'rules':rules,'fit_ids':allids,'val_f1':summary['final_val_f1'],'refit':True},out/'refit.pt')
        et=expert_scores(testids,st,states); scores=mix(et,rules); write_submission(out/'submission.csv',dict(zip(testids,top5(scores).tolist()))); np.savez_compressed(out/'test_predictions.npz',user_ids=testids,scores=scores,**{k+'_scores':x for k,x in et.items()})
    print(json.dumps({k:v for k,v in summary.items() if k!='validation'}),flush=True)

if __name__=='__main__': run(parser().parse_args())
