"""Convert reviewed source edges into name-aligned, positive-only association features."""
import argparse,csv,hashlib,json,unicodedata
from pathlib import Path
import numpy as np
from data_v7 import vocabulary

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s): return unicodedata.normalize('NFKC',str(s)).strip().casefold()
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def vocab(d):
    d=Path(d); return vocabulary(d/'symptoms.csv','symptom_id','symptom_name'), vocabulary(d/'items.csv','item_id','herb_name')
def index(names):
    out={}
    for i,n in enumerate(names):
        k=norm(n); out[k]=i if k not in out else None
    return out

def build(data,edges,approval,output,aliases=None):
    sy,he=vocab(data); si,hi=index(sy),index(he)
    ap=json.loads(Path(approval).read_text(encoding='utf-8'))
    source=ap.get('source',''); blocked=('ptm','tcm-pd','ckcest','tcm_pd','tcmm')
    if not source or any(x in source.lower() for x in blocked) or ap.get('approved') is not True or not all(str(ap.get(k,'')).strip() for k in ('source_url','license','competition_permission','independence_review')) or ap.get('edges_sha256')!=sha(edges):
        raise ValueError('Source approval, independence review and exact edge file hash required; benchmark-derived data forbidden')
    maps={}
    for r in read(aliases) if aliases else []:
        if r['source']!=source: continue
        typ=r['entity_type']; idx=si if typ=='symptom' else hi if typ=='herb' else None
        if idx is None or idx.get(norm(r['competition_name'])) is None: raise ValueError('invalid alias target')
        k=(typ,norm(r['external_name'])); v=idx[norm(r['competition_name'])]
        if k in maps and maps[k]!=v: raise ValueError('ambiguous alias')
        maps[k]=v
    m=np.zeros((len(sy),len(he)),np.float32); unmatched=[]; rows=read(edges)
    for r in rows:
        if r['source']!=source: raise ValueError('mixed or unapproved source')
        s=maps.get(('symptom',norm(r['symptom'])),si.get(norm(r['symptom']))); h=maps.get(('herb',norm(r['herb'])),hi.get(norm(r['herb'])))
        w=float(r['weight']);
        if not np.isfinite(w) or not 0<w<=1: raise ValueError('edge weight must lie in (0,1]')
        if s is None or h is None: unmatched.append(r); continue
        m[s,h]=max(m[s,h],w)
    if not m.any(): raise ValueError('no mapped associations; refusing empty knowledge')
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,matrix=m,symptom_names=np.asarray(sy),herb_names=np.asarray(he),approval=json.dumps(ap,ensure_ascii=False))
    report=dict(source=source,input_rows=len(rows),unmapped_rows=len(unmatched),mapped_unique_edges=int(np.count_nonzero(m)),symptoms_covered=int(m.any(1).sum()),herbs_covered=int(m.any(0).sum()),symptom_total=len(sy),herb_total=len(he),sha256=sha(output))
    output.with_suffix('.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    with output.with_name(output.stem+'_unmatched.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['source','symptom','herb','weight']); w.writeheader(); w.writerows(unmatched)
    return report

def load_knowledge(path,sy,he):
    with np.load(path,allow_pickle=False) as z:
        m=z['matrix'].astype(np.float32); ap=json.loads(str(z['approval']))
        if z['symptom_names'].tolist()!=sy or z['herb_names'].tolist()!=he or m.shape!=(len(sy),len(he)) or not np.isfinite(m).all() or np.any((m<0)|(m>1)) or not m.any() or ap.get('approved') is not True or not all(str(ap.get(k,'')).strip() for k in ('source','source_url','license','competition_permission','independence_review','edges_sha256')): raise ValueError('invalid/unapproved knowledge matrix')
        if any(x in ap['source'].lower() for x in ('ptm','tcm-pd','ckcest','tcm_pd','tcmm')): raise ValueError('excluded source')
    return m
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('data-dir','edges','approval','output'): p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--aliases',type=Path); a=p.parse_args(); print(json.dumps(build(a.data_dir,a.edges,a.approval,a.output,a.aliases),ensure_ascii=False,indent=2))
