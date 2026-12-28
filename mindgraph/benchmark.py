"""Reproducible benchmark: 90 synthetic graphs, controlled perturbation regimes."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import platform
import importlib.metadata
import time
import numpy as np
import pandas as pd
import scipy
import sklearn
import networkx as nx
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from .data import generate_dataset, graph_to_dict, NOISE
from .alignment import LabelEncoder, align, vocabulary, DEFAULT_THRESHOLD, SBERT_MODEL, SBERT_REVISION
from .similarity import edge_jaccard, edit_proxy, wl_features, wl_similarity

def truth_pairs(left,right):
    inv={c:v for v,c in right.truth.items()}
    return {(v,inv[c]) for v,c in left.truth.items() if c in inv}

def f1_counts(tp, fp, fn):
    p=tp/(tp+fp) if tp+fp else 0.
    r=tp/(tp+fn) if tp+fn else 0.
    return p,r,2*p*r/(p+r) if p+r else 0.

def cluster_similarity(mat, k=3):
    distances=np.clip(1-np.array(mat),0,1)
    distances=(distances+distances.T)/2
    np.fill_diagonal(distances,0)
    return AgglomerativeClustering(n_clusters=k,metric="precomputed",linkage="average").fit_predict(distances)

def run(seed=42, per_family=10, methods=("exact","tfidf"), output="results"):
    data=generate_dataset(seed,per_family)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    labels=vocabulary([s.graph for s in data])
    encoders={}
    encoder_seconds={}
    for method in methods:
        t=time.perf_counter()
        encoders[method]=LabelEncoder(method,labels)
        encoder_seconds[method]=time.perf_counter()-t
    rows=[];summary=[];clusters=[];pair_rows=[]
    for noise in NOISE:
        samples=[s for s in data if s.noise==noise]
        truth=[s.family for s in samples]
        n=len(samples)
        pairs=list(itertools.combinations(range(n),2))
        same=[truth[i]==truth[j] for i,j in pairs]
        wf=[wl_features(s.graph) for s in samples]
        wmat=np.eye(n)
        t=time.perf_counter()
        for i,j in pairs:
            wmat[i,j]=wmat[j,i]=wl_similarity(wf[i],wf[j])
        wl_time=time.perf_counter()-t
        for method,encoder in encoders.items():
            tp=fp=fn=0
            mats={"edge_jaccard":np.eye(n),"edit_similarity":np.eye(n)}
            timing=time.perf_counter()
            for i,j in pairs:
                a,b=samples[i],samples[j]
                matches=align(a.graph,b.graph,encoder)
                predicted={(m.left,m.right) for m in matches}
                target=truth_pairs(a,b)
                tp+=len(predicted&target);fp+=len(predicted-target);fn+=len(target-predicted)
                edge=edge_jaccard(a.graph,b.graph,matches)
                _,edit_d=edit_proxy(a.graph,b.graph,matches)
                mats["edge_jaccard"][i,j]=mats["edge_jaccard"][j,i]=edge
                mats["edit_similarity"][i,j]=mats["edit_similarity"][j,i]=1-edit_d
                pair_rows.append({"noise":noise,"method":method,"left":a.sample_id,"right":b.sample_id,
                                  "same_family":a.family==b.family,"edge_jaccard":edge,
                                  "edit_similarity":1-edit_d,
                                  "matched":len(predicted),"true_matches":len(target),
                                  "correct_matches":len(predicted&target)})
            elapsed=time.perf_counter()-timing
            p,r,f=f1_counts(tp,fp,fn)
            rows.append({"noise":noise,"method":method,"threshold":DEFAULT_THRESHOLD[method],
                         "precision":p,"recall":r,"alignment_f1":f,"pair_count":len(pairs),
                         "true_positives":tp,"false_positives":fp,"false_negatives":fn,
                         "pair_seconds":elapsed,"encoder_seconds":encoder_seconds[method]})
            for metric,mat in mats.items():
                predictions=cluster_similarity(mat)
                values=np.array([mat[i,j] for i,j in pairs])
                summary.append({"noise":noise,"method":method,"metric":metric,
                                "adjusted_rand_index":adjusted_rand_score(truth,predictions),
                                "same_family_auc":roc_auc_score(same,values),
                                "within_similarity":values[np.array(same)].mean(),
                                "between_similarity":values[~np.array(same)].mean()})
                clusters.extend({"noise":noise,"method":method,"metric":metric,"sample_id":s.sample_id,
                                 "family":s.family,"cluster":int(c)} for s,c in zip(samples,predictions))
        predictions=cluster_similarity(wmat)
        values=np.array([wmat[i,j] for i,j in pairs])
        summary.append({"noise":noise,"method":"raw_wl","metric":"wl_kernel",
                        "adjusted_rand_index":adjusted_rand_score(truth,predictions),
                        "same_family_auc":roc_auc_score(same,values),
                        "within_similarity":values[np.array(same)].mean(),
                        "between_similarity":values[~np.array(same)].mean()})
        clusters.extend({"noise":noise,"method":"raw_wl","metric":"wl_kernel","sample_id":s.sample_id,
                         "family":s.family,"cluster":int(c)} for s,c in zip(samples,predictions))
    pd.DataFrame(rows).to_csv(out/"alignment.csv",index=False,float_format="%.6f")
    pd.DataFrame(summary).to_csv(out/"comparison.csv",index=False,float_format="%.6f")
    pd.DataFrame(clusters).to_csv(out/"clusters.csv",index=False)
    pd.DataFrame(pair_rows).to_csv(out/"pairs.csv",index=False,float_format="%.6f")
    manifest={"seed":seed,"per_family_per_noise":per_family,"graph_count":len(data),
              "noise_levels":NOISE,"methods":list(methods),"thresholds":DEFAULT_THRESHOLD,
              "synthetic":True,"python":platform.python_version(),"numpy":np.__version__,
              "networkx":nx.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,
              "pandas":pd.__version__,"model":SBERT_MODEL if "sbert" in methods else None,
              "model_revision":SBERT_REVISION if "sbert" in methods else None,
              "sentence_transformers":importlib.metadata.version("sentence-transformers") if "sbert" in methods else None,
              "torch":importlib.metadata.version("torch") if "sbert" in methods else None}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (out/"dataset.json").write_text(json.dumps([{"id":s.sample_id,"family":s.family,"noise":s.noise,
                        "graph":graph_to_dict(s.graph),"evaluation_truth":s.truth} for s in data],indent=1)+"\n")
    return pd.DataFrame(rows), pd.DataFrame(summary)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--per-family",type=int,default=10)
    p.add_argument("--methods",nargs="+",choices=["exact","tfidf","sbert"],default=["exact","tfidf"],help="Specify all three to reproduce committed semantic benchmark")
    p.add_argument("--output",default="results")
    args=p.parse_args()
    align_summary,comparison=run(args.seed,args.per_family,tuple(dict.fromkeys(args.methods)),args.output)
    print(align_summary[["noise","method","alignment_f1","precision","recall"]].to_string(index=False))
    print(comparison[["noise","method","metric","adjusted_rand_index","same_family_auc"]].to_string(index=False))

if __name__=="__main__":
    main()
