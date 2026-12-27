"""Transfer an authorized independent source checkpoint by vocabulary name, never raw ID."""
import hashlib, json
from pathlib import Path
import torch
from transfer_v10 import align, write_map, norm

PREFIXES=('senc.','henc.','deep.','out.','cross.')

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def vocab_hash(h,s):
    return hashlib.sha256(json.dumps([h,s],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

class CheckpointTransfer:
    def __init__(self,path,herbs,symptoms,out,a):
        self.out=Path(out); self.mode=a.transfer_mode
        p=torch.load(path,map_location='cpu',weights_only=True)
        required={'scope','herbs','symptoms','records','dim','state_dict','history'}
        if not required<=p.keys(): raise ValueError('incomplete V11 checkpoint')
        if p['dim']!=a.dim: raise ValueError('checkpoint hidden dimension mismatch')
        self.sh,self.ss=p['herbs'],p['symptoms']; self.state=p['state_dict']
        for names in (self.sh,self.ss,herbs,symptoms):
            if not isinstance(names,list) or any(not isinstance(n,str) or not norm(n) for n in names): raise ValueError('invalid vocabulary')
            if len(set(map(norm,names)))!=len(names): raise ValueError('ambiguous normalized vocabulary')
        self.hm,self.sm=align(self.sh,herbs),align(self.ss,symptoms)
        write_map(self.out/'herb_mapping.csv',self.sh,herbs,self.hm)
        write_map(self.out/'symptom_mapping.csv',self.ss,symptoms,self.sm)
        if len(self.hm)!=len(herbs) or len(self.sm)!=len(symptoms): raise ValueError('target vocabulary not fully matched; inspect mapping CSVs')
        for k,v in self.state.items():
            if not isinstance(v,torch.Tensor) or not torch.is_floating_point(v) or not torch.isfinite(v).all(): raise ValueError('invalid tensor '+k)
        expected={'bias':(len(self.sh),),'hv':(len(self.sh),512),'sv':(len(self.ss)+1,512),'hid.weight':(len(self.sh),a.dim),'sid.weight':(len(self.ss)+1,a.dim)}
        for k,shape in expected.items():
            if k not in self.state or tuple(self.state[k].shape)!=shape: raise ValueError('source shape mismatch '+k)
        self.report={'checkpoint_sha256':digest(path),'source_scope':p['scope'],'source_records':p['records'],'source_herbs':len(self.sh),'source_symptoms':len(self.ss),'target_herbs':len(herbs),'target_symptoms':len(symptoms),'herb_matches':len(self.hm),'symptom_matches':len(self.sm),'herb_id_changed':sum(i!=j for i,j in self.hm.items()),'symptom_id_changed':sum(i!=j for i,j in self.sm.items()),'mode':self.mode,'source_authorization':'user attested; not independently verified','target_vocab_sha256':vocab_hash(herbs,symptoms)}
        self.save_report()
    def save_report(self):
        (self.out/'alignment_report.json').write_text(json.dumps(self.report,ensure_ascii=False,indent=2),encoding='utf-8')
    def pretrain(self,m,f,y,ids,sv,hv,a):
        # Called once per target fit and again for full refit; no source training occurs.
        params=dict(m.named_parameters()); state=self.state
        shared=[k for k in params if k.startswith(PREFIXES)]
        source_shared={k for k in state if k.startswith(PREFIXES)}
        if not shared or set(shared)!=source_shared: raise ValueError('shared architecture mismatch')
        for k in shared:
            if params[k].shape!=state[k].shape: raise ValueError('shared shape mismatch '+k)
        # Check mapped BGE vectors for consistency; target vectors are always retained.
        def cosine(src,dst,mapping,offset):
            si=torch.tensor([i+offset for i in mapping]); ti=torch.tensor([j+offset for j in mapping.values()]);
            x=src[si].float(); z=dst.detach().cpu()[ti].float()
            c=torch.nn.functional.cosine_similarity(x,z,dim=1)
            return {'mean':float(c.mean()),'min':float(c.min())}
        self.report['herb_bge_cosine']=cosine(state['hv'],m.hv,self.hm,0)
        self.report['symptom_bge_cosine']=cosine(state['sv'],m.sv,self.sm,1)
        self.save_report()
        if getattr(a,'transfer_experts','none')!='none' and self.mode in ('full','shared'):
            prefixes=('moe_',) if a.transfer_experts=='all' else ('moe_proj','moe_se','moe_bilinear','moe_fibi','moe_dcn','moe_deep')
            extra=[k for k in params if k.startswith(prefixes)]
            if not extra or any(k not in state or params[k].shape!=state[k].shape for k in extra): raise ValueError('MoE source mismatch')
            shared+=extra
        copied=[]
        with torch.no_grad():
            if self.mode in ('shared','full'):
                for k in shared: params[k].copy_(state[k]); copied.append(k)
            if self.mode in ('embedding','full'):
                for k,mapping,offset in [('hid.weight',self.hm,0),('sid.weight',self.sm,1)]:
                    si=torch.tensor([i+offset for i in mapping]); ti=torch.tensor([j+offset for j in mapping.values()],device=params[k].device)
                    params[k].index_copy_(0,ti,state[k][si].to(params[k])); copied.append(k)
                params['sid.weight'][0].zero_()
        row={'target_fit_rows':len(ids),'source_records':self.report['source_records'],'mode':self.mode,'copied_parameters':copied,'copied_numel':sum(params[k].numel() for k in copied),'bias_and_bge':'target initialization retained','checkpoint_sha256':self.report['checkpoint_sha256']}
        with (self.out/'transfer_audit.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
        print('checkpoint_transfer',json.dumps(row),flush=True)
        return [k for k in copied if k in shared]
