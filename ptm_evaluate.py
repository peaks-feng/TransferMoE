import argparse,csv,json
from pathlib import Path
import numpy as np

def evaluate(root,result):
    root=Path(root); result=Path(result)
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['scope'].startswith('PTM independent research')
    with (root/'research_test_truth.csv').open(encoding='utf-8') as f: truth={int(r['user_id']):set(json.loads(r['item_ids'])) for r in csv.DictReader(f)}
    with np.load(result/'test_predictions.npz',allow_pickle=False) as z:
        ids=z['user_ids']; scores=z['scores']; assert len(ids)==len(truth) and set(ids)==set(truth) and scores.shape==(len(ids),manifest['herbs']) and np.isfinite(scores).all()
        def metrics(s):
            top=np.argsort(-s,axis=1,kind='stable')[:,:5]; h=np.array([len(set(p)&truth[int(u)]) for u,p in zip(ids,top)]); n=np.array([len(truth[int(u)]) for u in ids]); return {'macro_f1_at5':float(np.mean(2*h/(5+n))),'precision_at5':float(np.mean(h/5)),'recall_at5':float(np.mean(h/n))}
        report={'scope':manifest['scope'],'n':len(ids),'embedding':manifest['embedding'],'final':metrics(scores),'experts':{k:metrics(z[k]) for k in z.files if k.endswith('_scores')}}
    (result/'ptm_research_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--result',required=True); a=p.parse_args(); evaluate(a.data,a.result)
