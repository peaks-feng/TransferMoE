"""Name-aligned, fold-local pretraining on source records already in target fit.
Never reads source test truth or uses source-only prescription labels.
"""
import csv, json, unicodedata
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from data_v7 import load_data, pad_symptoms, make_labels, duplicate_key
from stats_v7 import Store
from models_v7 import Cross
from ranking_v7 import per_loss


def norm(s):
    return ''.join(unicodedata.normalize('NFKC',s).split())


def align(source, target):
    a,b=defaultdict(list),defaultdict(list)
    for i,n in enumerate(source): a[norm(n)].append(i)
    for i,n in enumerate(target): b[norm(n)].append(i)
    return {v[0]:b[k][0] for k,v in a.items() if len(v)==1 and len(b.get(k,[]))==1}


def write_map(path,source,target,mapping):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['source_id','source_name','target_id','target_name','status'])
        for i,n in enumerate(source):
            j=mapping.get(i); w.writerow([i,n,j if j is not None else '',target[j] if j is not None else '', 'exact_normalized' if j is not None else 'unmatched_or_ambiguous'])


class SourceTransfer:
    def __init__(self,source_dir,herbs,symptoms,out):
        sf,sy,_,sh,ss=load_data(source_dir)
        hm,sm=align(sh,herbs),align(ss,symptoms)
        write_map(out/'herb_mapping.csv',sh,herbs,hm); write_map(out/'symptom_mapping.csv',ss,symptoms,sm)
        self.records={}
        for u,hs in sy.items():
            if not all(h in hm for h in hs) or not all(s in sm for s in sf[u]): continue
            s=tuple(sorted(sm[i] for i in sf[u])); h=tuple(sorted(hm[i] for i in hs))
            self.records[(s,h)]=(s,h) # deduplicate source records
        self.report={'source_train_rows':len(sy),'herb_matches':len(hm),'source_herbs':len(sh),'target_herbs':len(herbs),'symptom_matches':len(sm),'source_symptoms':len(ss),'target_symptoms':len(symptoms),'mapped_unique_source_records':len(self.records),'scope':'source records must exactly match current target fit labels; no source-only labels'}
        (out/'alignment_report.json').write_text(json.dumps(self.report,ensure_ascii=False,indent=2),encoding='utf-8')
        self.out=out

    def select(self,f,y,ids):
        known={duplicate_key(f,y,u) for u in ids}
        records=[self.records[k] for k in sorted(known & self.records.keys())]
        return {i:list(s) for i,(s,h) in enumerate(records)}, {i:set(h) for i,(s,h) in enumerate(records)}

    def pretrain(self,m,f,y,ids,sv,hv,a):
        ef,ey=self.select(f,y,ids); n=len(ey)
        if n<max(10,a.folds*2): raise ValueError(f'Only {n} eligible source records; no safe pretraining possible')
        # Same target BGE and catalogue, separate source-only statistics.
        st=Store(ef,ey,list(ey),len(sv),len(hv),sv.numpy(),a.folds,a.split_seed,a.oof,a.stat_gamma,True)
        src=Cross(sv,hv,a.dim,a.dropout,a.stat_input,a.prior_strength,a).to(a.device)
        opt=torch.optim.AdamW(src.parameters(),lr=a.pretrain_lr,weight_decay=a.weight_decay)
        rng=np.random.default_rng(a.seed+123)
        for ep in range(1,a.pretrain_epochs+1):
            src.train(); total=0.
            order=rng.permutation(n).tolist()
            for start in range(0,n,a.batch_size):
                b=order[start:start+a.batch_size]; x=pad_symptoms(ef,b,a.device)
                z=torch.from_numpy(st.batch(b,True)).to(a.device); t=make_labels(b,ey,len(hv),a.device)
                loss=per_loss(src(x,z),t,a,ep).mean()
                if not torch.isfinite(loss): raise RuntimeError('nonfinite source loss')
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(src.parameters(),5.); opt.step(); total+=float(loss.detach())*len(b)
            print('source_pretrain',json.dumps({'epoch':ep,'records':n,'loss':total/n}),flush=True)
        shared=copy_shared(src,m)
        with (self.out/'transfer_audit.jsonl').open('a',encoding='utf-8') as o:
            o.write(json.dumps({'target_fit_rows':len(ids),'eligible_unique_source_rows':n,'transferred_parameters':shared})+'\n')
        return shared


def copy_shared(src,dst):
    # Explicit allowlist: no entity embeddings, biases, BGE buffers or optimizer state.
    prefixes=('senc.','henc.','deep.','out.','cross.')
    source=dict(src.named_parameters()); copied=[]
    with torch.no_grad():
        for k,p in dst.named_parameters():
            if k.startswith(prefixes):
                if k not in source or source[k].shape!=p.shape: raise ValueError('incompatible shared layer '+k)
                p.copy_(source[k]); copied.append(k)
    if not copied: raise ValueError('no shared layers')
    return copied
