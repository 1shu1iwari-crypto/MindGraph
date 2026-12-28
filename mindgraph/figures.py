"""Generate publication-style SVG figures from committed benchmark CSV files."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",default="results")
    p.add_argument("--output",default="docs/figures")
    a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(Path(a.results)/"robustness_alignment.csv")
    comp=pd.read_csv(Path(a.results)/"robustness_comparison.csv")
    order=["low","medium","high"]
    colors={"exact":"#64748b","tfidf":"#2563eb","sbert":"#0d9488","raw_wl":"#e76f51"}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"svg.fonttype":"none"})
    fig,ax=plt.subplots(figsize=(8.2,4.7),layout="constrained")
    for method in data.method.unique():
        x=data[data.method==method].groupby("noise").alignment_f1.agg(["mean","std"]).reindex(order)
        ax.errorbar(order,x["mean"],yerr=x["std"],marker="o",linewidth=2,capsize=4,label=method.upper(),color=colors[method])
    ax.set_ylim(0,1.04);ax.set_ylabel("Node alignment F1");ax.set_xlabel("Synthetic perturbation level")
    ax.set_title("Semantic alignment improves label recovery",loc="left",fontweight="bold")
    ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,loc="lower left")
    fig.savefig(out/"alignment_f1.svg",metadata={"Date":None});plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    c=comp[(comp.metric=="edit_similarity")|(comp.metric=="wl_kernel")]
    for metric,ax,title in zip(["same_family_auc","adjusted_rand_index"],axes,
                               ["Pair discrimination (ROC AUC)","Family clustering (ARI)"]):
        for method in c.method.unique():
            d=c[c.method==method].groupby("noise")[metric].agg(["mean","std"]).reindex(order)
            ax.errorbar(order,d["mean"],yerr=d["std"],marker="o",linewidth=2,capsize=3,label=method.upper(),color=colors[method])
        ax.grid(axis="y",alpha=.2);ax.set_title(title,loc="left",fontweight="bold");ax.set_xlabel("Synthetic perturbation level")
    axes[0].axhline(.5,color="#94a3b8",ls="--",lw=1);axes[0].set_ylim(.35,1.04)
    axes[1].axhline(0,color="#94a3b8",ls="--",lw=1);axes[1].set_ylim(-.16,1.05)
    axes[0].legend(frameon=False,loc="lower left")
    fig.suptitle("Structure recovery degrades as noise increases",fontweight="bold")
    fig.savefig(out/"family_recovery.svg",metadata={"Date":None});plt.close(fig)
if __name__=="__main__":
    main()
