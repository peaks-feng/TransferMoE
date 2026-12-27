"""Synthetic test fixtures, never real medical data."""
import csv,json,tempfile,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from prepare_knowledge_v9 import build,load_knowledge,sha
from models_v9 import KnowledgeFormer
from external_prescriptions_v9 import prepare as prepare_external
from train_v9 import parser

def table(p,header,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)
def main():
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp); data=d/'data'; data.mkdir(); feat=d/'features'; feat.mkdir(); ns,nh=12,25
        sn=[f'SYNTHETIC_S{i}' for i in range(ns)]; hn=[f'SYNTHETIC_H{i}' for i in range(nh)]
        table(data/'symptoms.csv',['symptom_id','symptom_name'],enumerate(sn)); table(data/'items.csv',['item_id','herb_name'],enumerate(hn))
        rng=np.random.default_rng(2026); users=[]; edges=[]
        for i in range(100):
            s=sorted(rng.choice(ns,int(rng.integers(1,5)),replace=False).tolist()); users.append((i,json.dumps(s)))
            if i<80:
                h=set((j*2)%nh for j in s)|set(rng.choice(nh,4,replace=False).tolist()); edges.extend((i,j) for j in sorted(h))
        table(data/'user_features.csv',['user_id','symptom_ids'],users); table(data/'test.csv',['user_id','symptom_ids'],users[80:]); table(data/'train_interactions.csv',['user_id','item_id'],edges)
        sv=rng.normal(size=(ns,512)).astype(np.float32); hv=rng.normal(size=(nh,512)).astype(np.float32)
        np.savez(feat/'symptom_bge.npz',symptom_ids=np.arange(ns),symptom_names=sn,vectors=sv); np.savez(feat/'herb_bge.npz',item_ids=np.arange(nh),herb_names=hn,vectors=hv)
        e=d/'edges.csv'; table(e,['source','symptom','herb','weight'],[('synthetic_fixture',s,hn[(i*2)%nh],1) for i,s in enumerate(sn)])
        ap=d/'approval.json'; obj=dict(approved=False,source='synthetic_fixture',source_url='synthetic fixture, no external source',license='test only',competition_permission='test only',independence_review='synthetic only',edges_sha256=sha(e)); ap.write_text(json.dumps(obj)); k=d/'knowledge.npz'
        try: build(data,e,ap,k); raise AssertionError('unapproved accepted')
        except ValueError: pass
        obj['approved']=True; ap.write_text(json.dumps(obj)); report=build(data,e,ap,k); assert report['mapped_unique_edges']==ns
        mat=load_knowledge(k,sn,hn); assert mat.sum()==ns
        a=parser().parse_args(['--output-dir','unused','--dim','16','--candidate-chunk','7','--field-qkv','--field-gate','--dynamic-prior'])
        torch.set_num_threads(2); torch.manual_seed(2026); m=KnowledgeFormer(torch.from_numpy(sv),torch.from_numpy(hv),a,True,mat).eval()
        torch.nn.init.normal_(m.knowledge_head[-1].weight,std=.03); x=torch.tensor([[1,2,0],[3,0,0]]); z=torch.rand(2,nh,37)*.8+.01
        with torch.no_grad(): assert torch.allclose(m(x,z),m(x[:,[2,0,1]],z),atol=2e-6)
        m.train(); m(x,z).sum().backward(); assert m.knowledge_head[-1].weight.grad.abs().sum()>0
        print('PASS approval rejection, exact mapping, knowledge gradient, permutation',flush=True)
        raw=d/'external.jsonl'; raw.write_text('\n'.join(json.dumps(dict(source='synthetic_fixture',record_id=str(i),symptoms=[sn[i]],herbs=[hn[(i*2)%nh],hn[(i*2+1)%nh]])) for i in range(ns)))
        obj['prescriptions_sha256']=sha(raw); ap.write_text(json.dumps(obj)); ex=d/'external_processed.json'; assert prepare_external(data,raw,ap,ex)['mapped']==ns
        cmd=[sys.executable,'train_v9.py','--data-dir',str(data),'--features-dir',str(feat),'--output-dir',str(d/'run'),'--device','cpu','--threads','2','--epochs','1','--dim','16','--batch-size','16','--candidate-chunk','25','--experts','stat,adaptive,knn,cross,field,unified','--field-qkv','--field-gate','--dynamic-prior','--honest','--fusion','--fusion-kind','score','--fusion-grid','4','--ranking','soft','--rank-weight','.05','--tau','1','--ema','.95','--cosine','--knowledge-file',str(k),'--external-prescriptions',str(ex),'--external-epochs','1','--submit','--refit']
        subprocess.run(cmd,check=True); run=d/'run'
        assert (run/'cal_predictions.npz').exists() and (run/'refit.pt').exists()
        with np.load(run/'test_predictions.npz') as q: assert q['scores'].shape==(20,nh)
        subprocess.run([sys.executable,'train_v9.py','--data-dir',str(data),'--features-dir',str(feat),'--output-dir',str(d/'reload'),'--predict-from',str(run),'--use-refit','--device','cpu','--threads','2'],check=True)
        assert (run/'submission.csv').read_bytes()==(d/'reload'/'submission.csv').read_bytes()
        print('PASS synthetic train/calibration/refit/checkpoint reload and submission equality',flush=True)
if __name__=='__main__': main()
