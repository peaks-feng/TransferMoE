import csv,json,tempfile,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from transfer_v10 import align,copy_shared
from models_v7 import Cross
from train_v10 import parser

def write(p,head,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(head); w.writerows(rows)

def fixture(root,reverse=False):
    d=root/'data'; d.mkdir(parents=True); feat=root/'features'; feat.mkdir()
    h=['药'+str(i) for i in range(12)]; s=['症'+str(i) for i in range(10)]
    hh=h[::-1] if reverse else h; ss=s[::-1] if reverse else s
    write(d/'items.csv',['item_id','herb_name'],enumerate(hh)); write(d/'symptoms.csv',['symptom_id','symptom_name'],enumerate(ss))
    rng=np.random.default_rng(12); rows=[]; labels=[]
    for u in range(130):
        sx=sorted(ss.index(s[i]) for i in rng.choice(10,2,replace=False)); rows.append((u,json.dumps(sx)))
        if u<120:
            hx=sorted(hh.index(h[i]) for i in rng.choice(12,3,replace=False)); labels.extend((u,i) for i in hx)
    write(d/'user_features.csv',['user_id','symptom_ids'],rows); write(d/'test.csv',['user_id','symptom_ids'],rows[120:]); write(d/'train_interactions.csv',['user_id','item_id'],labels)
    for names,fn,ik,nk in [(hh,'herb_bge.npz','item_ids','herb_names'),(ss,'symptom_bge.npz','symptom_ids','symptom_names')]:
        v=rng.normal(size=(len(names),512)).astype('float32'); np.savez(feat/fn,**{ik:np.arange(len(names)),nk:np.array(names),'vectors':v})

if __name__=='__main__':
    assert align(['甘草','黄芪'],['黄芪','甘草'])=={0:1,1:0}
    assert align(['A','Ａ'],['A'])=={}
    a=parser().parse_args(['--output-dir','unused']); sv=torch.randn(10,512); hv=torch.randn(12,512)
    src=Cross(sv,hv,32,.15,1,1,a); dst=Cross(sv,hv,32,.15,1,1,a); before=dst.sid.weight.clone(); copy_shared(src,dst); assert torch.equal(before,dst.sid.weight); assert torch.equal(src.deep[0].weight,dst.deep[0].weight)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); fixture(p/'target'); fixture(p/'source',True); out=p/'out'
        cmd=[sys.executable,'train_v10.py','--data-dir',str(p/'target/data'),'--features-dir',str(p/'target/features'),'--source-data',str(p/'source/data'),'--output-dir',str(out),'--honest','--fusion','--fusion-kind','score','--cross-prior5','--epochs','1','--pretrain-epochs','1','--batch-size','16','--folds','3','--dim','8','--threads','1','--ranking','soft','--tau','1','--submit','--refit']
        subprocess.run(cmd,check=True); audit=[json.loads(x) for x in (out/'transfer_audit.jsonl').read_text().splitlines()]; assert len(audit)==2 and all(x['eligible_unique_source_rows']<=x['target_fit_rows'] for x in audit); assert (out/'submission.csv').exists(); assert len((out/'submission.csv').read_text().splitlines())==11
    print('V10 tests passed')
