"""Fixed candidate submissions from existing V8 scores; no tuning on test labels."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from data_v7 import write_submission
from train_v9 import top5,per_f1
RULES={'original':(.25,0,.75),'field80_unified20':(0,.8,.2),'field_only':(0,1,0),'equal':(1/3,1/3,1/3)}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--val',required=True); p.add_argument('--test',required=True); p.add_argument('--out',required=True,type=Path); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    names=('cross_scores','field_scores','unified_scores'); report={}
    with np.load(a.val,allow_pickle=False) as v,np.load(a.test,allow_pickle=False) as t:
        for z in (v,t):
            assert len(set(z['user_ids'].tolist()))==len(z['user_ids'])
            for n in names: assert z[n].shape==(len(z['user_ids']),805) and np.isfinite(z[n]).all()
        for key,w in RULES.items():
            vs=sum(v[n]*k for n,k in zip(names,w)); ts=sum(t[n]*k for n,k in zip(names,w)); pred=top5(ts)
            write_submission(a.out/(key+'.csv'),dict(zip(t['user_ids'].tolist(),pred.tolist())))
            report[key]={'weights':dict(zip(names,w)),'val_f1':float(per_f1(vs,v['targets']).mean()),'test_rows':len(pred),'distinct_herbs':int(len(np.unique(pred))),'validation_note':'post-hoc diagnostic, not independent; platform unknown except user-reported original'}
    (a.out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
if __name__=='__main__': main()
