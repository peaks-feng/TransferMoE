"""Reviewed, independently sourced fully mapped prescriptions for transfer learning.
Input JSONL records: {source, record_id, symptoms:[names], herbs:[names]}.
No arbitrary fuzzy matching; incomplete rows rejected, not converted to false negatives.
"""
import argparse,json
from pathlib import Path
from prepare_knowledge_v9 import vocab,index,norm,read,sha

BLOCKED=('ptm','tcm-pd','ckcest','tcm_pd','tcmm')
def validate_approval(ap,source,hash_key='prescriptions_sha256'):
    if not source or any(x in source.lower() for x in BLOCKED) or ap.get('source')!=source or ap.get('approved') is not True or not all(str(ap.get(k,'')).strip() for k in ('source_url','license','competition_permission','independence_review',hash_key)):
        raise ValueError('External prescription source not approved/independent')
def prepare(data,raw,approval,out,aliases=None):
    sy,he=vocab(data); indexes={'symptom':index(sy),'herb':index(he)}
    ap=json.loads(Path(approval).read_text(encoding='utf-8')); source=ap.get('source',''); validate_approval(ap,source)
    if ap['prescriptions_sha256']!=sha(raw): raise ValueError('raw hash mismatch')
    alias={}
    for r in read(aliases) if aliases else []:
        if r['source']!=source: continue
        typ=r['entity_type']; dest=indexes[typ].get(norm(r['competition_name'])); key=(typ,norm(r['external_name']))
        if dest is None or (key in alias and alias[key]!=dest): raise ValueError('invalid/ambiguous alias')
        alias[key]=dest
    mapped=[]; seen=set(); rid=set(); rejected=dups=0
    for line in Path(raw).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if r['source']!=source or not str(r['record_id']).strip() or r['record_id'] in rid: raise ValueError('invalid or duplicate record ID/source')
        rid.add(r['record_id']); vals=[]
        for typ,field in [('symptom','symptoms'),('herb','herbs')]:
            x=r[field]
            if not isinstance(x,list) or not x or not all(isinstance(v,str) and v.strip() for v in x): raise ValueError('invalid entity list')
            vals.append([alias.get((typ,norm(v)),indexes[typ].get(norm(v))) for v in x])
        if any(v is None for arr in vals for v in arr): rejected+=1; continue
        s,h=map(lambda x:sorted(set(x)),vals); key=(tuple(s),tuple(h))
        if key in seen: dups+=1; continue
        seen.add(key); mapped.append({'symptom_ids':s,'item_ids':h,'record_id':r['record_id']})
    if not mapped: raise ValueError('No fully mapped independent records')
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True); obj={'approval':ap,'symptom_names':sy,'herb_names':he,'records':mapped,'report':{'source_rows':len(rid),'rejected_unmapped':rejected,'duplicates_removed':dups,'mapped':len(mapped)}}; out.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf-8'); return obj['report']
def load(path,sy,he):
    obj=json.loads(Path(path).read_text(encoding='utf-8')); ap=obj['approval']; validate_approval(ap,ap.get('source',''))
    if obj['symptom_names']!=sy or obj['herb_names']!=he: raise ValueError('external vocabulary mismatch')
    f={}; y={}; seen=set()
    for i,r in enumerate(obj['records']):
        s,h=r['symptom_ids'],r['item_ids']
        for seq,n in ((s,len(sy)),(h,len(he))):
            if not isinstance(seq,list) or not seq or any(type(v)!=int or not 0<=v<n for v in seq) or len(set(seq))!=len(seq): raise ValueError('invalid external IDs')
        key=(tuple(sorted(s)),tuple(sorted(h)))
        if key in seen: continue
        seen.add(key); f[i]=s; y[i]=set(h)
    if not f: raise ValueError('empty external prescriptions')
    return f,y
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('data-dir','raw','approval','out'): p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--aliases',type=Path); a=p.parse_args(); print(json.dumps(prepare(a.data_dir,a.raw,a.approval,a.out,a.aliases),ensure_ascii=False,indent=2))
