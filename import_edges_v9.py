"""Explicit source column adapter. Output still requires provenance approval.
For ID-based sources join the original entity mapping tables first (or use reviewed aliases).
"""
import argparse,csv
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True,type=Path); p.add_argument('--output',required=True,type=Path); p.add_argument('--source',required=True); p.add_argument('--symptom-column',required=True); p.add_argument('--herb-column',required=True); p.add_argument('--fdr-column'); p.add_argument('--max-fdr',type=float,default=.05); a=p.parse_args()
    d=pd.read_excel(a.input,dtype=str) if a.input.suffix.lower()=='.xlsx' else pd.read_csv(a.input,dtype=str,encoding='utf-8-sig'); cols=[a.symptom_column,a.herb_column]+([a.fdr_column] if a.fdr_column else []); print('columns:',list(d.columns)); d=d[cols].dropna();
    if a.fdr_column: d=d[pd.to_numeric(d[a.fdr_column],errors='coerce').le(a.max_fdr)]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['source','symptom','herb','weight']); w.writerows((a.source,s,h,1.) for s,h in d[[a.symptom_column,a.herb_column]].drop_duplicates().itertuples(index=False,name=None) if str(s).strip() and str(h).strip())
if __name__=='__main__': main()
