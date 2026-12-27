"""Convert the official PTM split into an isolated V9 research dataset."""
import argparse,csv,json,zipfile,hashlib
from pathlib import Path
import numpy as np

def prepare(archive,root,embedding='bge',model='BAAI/bge-small-zh-v1.5'):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()): raise ValueError('Use a new, empty PTM research directory')
    with zipfile.ZipFile(archive) as z:
        def lines(name):
            paths=[n for n in z.namelist() if n.endswith('/data/'+name+'.txt')]
            if len(paths)!=1: raise ValueError(name)
            return z.read(paths[0]).decode('utf-8-sig').splitlines()
        herbs=lines('herbs_contains'); symptoms=lines('symptom_contains')
        def rows(name,n):
            result=[sorted(set(map(int,x.split()))) for x in lines(name)]
            if any(not x or min(x)<0 or max(x)>=n for x in result): raise ValueError(name)
            return result
        st=rows('pre_symptoms_train',len(symptoms)); ht=rows('pre_herbs_train',len(herbs)); se=rows('pre_symptoms_test',len(symptoms)); he=rows('pre_herbs_test',len(herbs))
    if len(st)!=len(ht) or len(se)!=len(he): raise ValueError('unaligned records')
    d=root/'data'; f=root/'features'; d.mkdir(); f.mkdir()
    def write(path,header,records):
        with path.open('w',encoding='utf-8',newline='') as o:
            w=csv.writer(o); w.writerow(header); w.writerows(records)
    write(d/'items.csv',['item_id','herb_name'],enumerate(herbs)); write(d/'symptoms.csv',['symptom_id','symptom_name'],enumerate(symptoms))
    write(d/'user_features.csv',['user_id','symptom_ids'],((i,json.dumps(s)) for i,s in enumerate(st+se)))
    write(d/'train_interactions.csv',['user_id','item_id'],((i,h) for i,hs in enumerate(ht) for h in hs))
    write(d/'test.csv',['user_id','symptom_ids'],((len(st)+i,json.dumps(s)) for i,s in enumerate(se)))
    write(root/'research_test_truth.csv',['user_id','item_ids'],((len(st)+i,json.dumps(h)) for i,h in enumerate(he)))
    if embedding=='bge':
        from sentence_transformers import SentenceTransformer
        encoder=SentenceTransformer(model)
        def encode(names): return encoder.encode(names,batch_size=64,normalize_embeddings=True,show_progress_bar=True).astype('float32')
    else:
        # Explicit nonsemantic ablation: deterministic signed character ngram hashing.
        def encode(names):
            a=np.zeros((len(names),512),np.float32)
            for i,n in enumerate(names):
                for k in (1,2,3):
                    for j in range(len(n)-k+1):
                        h=hashlib.sha256(n[j:j+k].encode()).digest(); a[i,int.from_bytes(h[:4],'little')%512]+=1 if h[4]%2 else -1
            return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
    for names,fn,ik,nk in [(herbs,'herb_bge.npz','item_ids','herb_names'),(symptoms,'symptom_bge.npz','symptom_ids','symptom_names')]:
        v=encode(names)
        if v.shape!=(len(names),512): raise ValueError('Expected 512 dimensional embeddings')
        np.savez_compressed(f/fn,**{ik:np.arange(len(names)),nk:np.array(names),'vectors':v})
    report={'scope':'PTM independent research only; never competition submission or transfer','train':len(st),'test':len(se),'herbs':len(herbs),'symptoms':len(symptoms),'embedding':embedding,'model':model if embedding=='bge' else None,'source_sha256':hashlib.sha256(Path(archive).read_bytes()).hexdigest()}
    (root/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--zip',required=True); p.add_argument('--out',required=True); p.add_argument('--embedding',choices=['bge','hash'],default='bge'); p.add_argument('--model',default='BAAI/bge-small-zh-v1.5'); a=p.parse_args(); prepare(a.zip,a.out,a.embedding,a.model)
