import tempfile, subprocess, sys, json, csv
from pathlib import Path
import torch
from selftest_v10 import fixture
from models_v7 import Cross
from train_v12 import parser
from checkpoint_v12 import CheckpointTransfer
from data_v7 import load_data,load_name_vectors

with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp); fixture(p/'target'); d=p/'target/data'; feat=p/'target/features'
    _,_,_,h,s=load_data(d)
    sv=load_name_vectors(feat/'symptom_bge.npz',s,'symptom_ids','symptom_names'); hv=load_name_vectors(feat/'herb_bge.npz',h,'item_ids','herb_names')
    a=parser().parse_args(['--output-dir',str(p/'audit'),'--dim','8','--cross-prior5']); a.output_dir.mkdir()
    src=Cross(sv.flip(0),torch.cat([hv.flip(0),torch.randn(1,512)]),8,.15,1,1.,a)
    with torch.no_grad():
        src.hid.weight.copy_(torch.arange(13)[:,None].expand(-1,8)); src.sid.weight.copy_(torch.arange(11)[:,None].expand(-1,8)); src.bias.fill_(3); src.out.weight.fill_(.02)
    ck=p/'source.pt'; torch.save(dict(scope='synthetic independent',herbs=h[::-1]+['extra'],symptoms=s[::-1],records=123,dim=8,state_dict=src.state_dict(),history=[]),ck)
    t=CheckpointTransfer(ck,h,s,a.output_dir,a); dst=Cross(sv,hv,8,.15,1,1.,a); t.pretrain(dst,None,None,[0],sv,hv,a)
    assert torch.equal(dst.hid.weight[:,0],torch.arange(11,-1,-1).float())
    assert torch.equal(dst.sid.weight[1:,0],torch.arange(10,0,-1).float()) and dst.sid.weight[0].eq(0).all()
    assert dst.bias.eq(0).all() and torch.equal(dst.hv,hv) and torch.equal(dst.sv[1:],sv) and torch.equal(dst.out.weight,src.out.weight)
    for mode in ['shared','embedding']:
        a.transfer_mode=mode; t=CheckpointTransfer(ck,h,s,a.output_dir,a); m=Cross(sv,hv,8,.15,1,1.,a); before=m.hid.weight.clone(); t.pretrain(m,None,None,[0],sv,hv,a)
        assert torch.equal(m.hid.weight,before)==(mode=='shared'); assert torch.equal(m.out.weight,src.out.weight)==(mode=='shared')
    out=p/'out'; cmd=[sys.executable,'train_v12.py','--data-dir',str(d),'--features-dir',str(feat),'--pretrained-checkpoint',str(ck),'--confirm-source-authorized','--output-dir',str(out),'--honest','--fusion','--fusion-kind','score','--cross-prior5','--epochs','1','--batch-size','16','--folds','3','--dim','8','--threads','1','--ranking','soft','--tau','1','--ema','.995','--cosine','--submit','--refit']
    subprocess.run(cmd,check=True); rows=[json.loads(x) for x in (out/'transfer_audit.jsonl').read_text().splitlines()]; assert len(rows)==2 and rows[-1]['target_fit_rows']==120
    with (out/'submission.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f)); assert len(rows)==10 and all(len(set(json.loads(r['item_ids'])))==5 for r in rows)
    pred=p/'pred'; ck.unlink(); subprocess.run([sys.executable,'train_v12.py','--data-dir',str(d),'--features-dir',str(feat),'--predict-from',str(out),'--use-refit','--output-dir',str(pred),'--threads','1'],check=True)
    assert (out/'submission.csv').read_bytes()==(pred/'submission.csv').read_bytes()
print('V12 tests passed')
