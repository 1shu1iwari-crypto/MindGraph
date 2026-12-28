"""Repeat synthetic experiments at multiple seeds, aggregate seed-level measures."""
from __future__ import annotations
import argparse
from pathlib import Path
import tempfile
import pandas as pd
from .benchmark import run

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--methods",nargs="+",choices=["exact","tfidf","sbert"],default=["exact","tfidf"])
    p.add_argument("--per-family",type=int,default=10)
    p.add_argument("--output",default="results")
    a=p.parse_args()
    ars=[];comps=[]
    for seed in a.seeds:
        with tempfile.TemporaryDirectory() as tmp:
            ar,comp=run(seed,a.per_family,tuple(dict.fromkeys(a.methods)),tmp)
        ars.append(ar.assign(seed=seed));comps.append(comp.assign(seed=seed))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ar=pd.concat(ars,ignore_index=True);co=pd.concat(comps,ignore_index=True)
    ar.to_csv(out/"robustness_alignment.csv",index=False,float_format="%.6f")
    co.to_csv(out/"robustness_comparison.csv",index=False,float_format="%.6f")
    print(ar.groupby(["noise","method"]).alignment_f1.agg(["mean","std"]).to_string())
    print(co.groupby(["noise","method","metric"])[["adjusted_rand_index","same_family_auc"]].mean().to_string())
if __name__=="__main__":
    main()
