"""MindGraph Streamlit research explorer. Launch: streamlit run app.py."""
from __future__ import annotations
import json
from importlib.util import find_spec
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from mindgraph.data import generate_dataset,graph_from_dict,graph_to_dict
from mindgraph.alignment import LabelEncoder,align,vocabulary,DEFAULT_THRESHOLD
from mindgraph.similarity import compare,aligned_sets
from mindgraph.visualize import graph_figure,overlay_figure

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="MindGraph | Mental model lab",page_icon="◉",layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.2rem;max-width:1320px}
div[data-testid="stMetric"]{border:1px solid #dbe4ec;border-radius:12px;padding:13px;background:#f8fafc}
h1,h2,h3{letter-spacing:-.02em} div[data-testid="stMetricValue"]{font-feature-settings:"tnum"}
</style>""",unsafe_allow_html=True)
st.title("MindGraph · Mental model lab")
st.caption("RESEARCH PROTOTYPE  /  SYNTHETIC DATA ONLY  /  GRAPH ALIGNMENT")
st.write("Explore how differently worded descriptions of AI systems can be aligned and compared as directed graphs. The built-in dataset is simulated, not collected from people.")
@st.cache_data
def samples_for(seed):
    return generate_dataset(seed,10)
@st.cache_resource
def make_encoder(method, labels):
    return LabelEncoder(method,list(labels))
@st.cache_data
def benchmark_tables():
    return (pd.read_csv(ROOT/"results/alignment.csv"),pd.read_csv(ROOT/"results/comparison.csv"),
            pd.read_csv(ROOT/"results/clusters.csv"),pd.read_csv(ROOT/"results/pairs.csv"))

tab1,tab2,tab3,tab4=st.tabs(["Pair comparison","Experiment results","Dataset explorer","Methods & limitations"])
with st.sidebar:
    st.header("Comparison controls")
    seed=st.number_input("Synthetic seed",value=42,min_value=0,max_value=999999,step=1)
    has_sbert = find_spec("sentence_transformers") is not None
    available_methods = ["tfidf","exact"] + (["sbert"] if has_sbert else [])
    method=st.selectbox("Label alignment",available_methods,format_func=lambda x:{"tfidf":"Character TF-IDF","exact":"Exact normalized labels","sbert":"Sentence-BERT (optional)"}[x])
    if not has_sbert:
        st.caption("Live Sentence-BERT requires the optional local dependencies. Its precomputed benchmark results are still available in Experiment results.")
    threshold=st.slider("Match threshold",0.0,0.99,DEFAULT_THRESHOLD[method],0.01)
    st.caption("One-to-one Hungarian assignment with unmatched nodes allowed. Higher threshold reduces weak matches.")
samples=samples_for(int(seed))
lookup={s.sample_id:s for s in samples}
with tab1:
    st.subheader("Compare two mental models")
    mode=st.radio("Input mode",["Built-in synthetic samples","Custom graph JSON"],horizontal=True)
    if mode=="Built-in synthetic samples":
        c1,c2=st.columns(2)
        with c1:
            left=st.selectbox("Graph A",list(lookup),index=30)
        with c2:
            right=st.selectbox("Graph B",list(lookup),index=41)
        a,b=lookup[left].graph,lookup[right].graph
        st.caption(f"A: {lookup[left].family} / {lookup[left].noise} noise · B: {lookup[right].family} / {lookup[right].noise} noise")
    else:
        c1,c2=st.columns(2)
        with c1:
            raw_a=st.text_area("Graph A JSON",json.dumps(graph_to_dict(samples[30].graph),indent=2),height=240)
        with c2:
            raw_b=st.text_area("Graph B JSON",json.dumps(graph_to_dict(samples[41].graph),indent=2),height=240)
        try:
            a,b=graph_from_dict(json.loads(raw_a)),graph_from_dict(json.loads(raw_b))
        except (ValueError,TypeError,KeyError) as exc:
            st.error(f"Invalid graph: {exc}");st.stop()
    try:
        enc=make_encoder(method,tuple(sorted(set(vocabulary([a,b])))))
        matches=align(a,b,enc,threshold)
    except (ImportError,OSError,RuntimeError,ValueError) as exc:
        st.error(f"Encoder unavailable: {exc}. Select Exact or TF-IDF, or install requirements-semantic.txt for SBERT.")
        st.stop()
    scores=compare(a,b,matches)
    cards=st.columns(4)
    cards[0].metric("Aligned nodes",str(len(matches)))
    cards[1].metric("Edge Jaccard",f"{scores['edge_jaccard']:.3f}")
    cards[2].metric("Edit-proxy similarity",f"{scores['edit_similarity']:.3f}")
    cards[3].metric("Raw WL similarity",f"{scores['wl_similarity']:.3f}")
    c1,c2=st.columns(2)
    c1.plotly_chart(graph_figure(a,"Graph A","left"),width="stretch")
    c2.plotly_chart(graph_figure(b,"Graph B","right"),width="stretch")
    st.plotly_chart(overlay_figure(a,b,matches),width="stretch")
    st.caption("Green: common after alignment · Blue: unique to A · Coral: unique to B. Arrows represent directed relations.")
    st.subheader("Node correspondence")
    table=pd.DataFrame([{"Graph A":a.nodes[m.left]["label"],"Graph B":b.nodes[m.right]["label"],
                         "Alignment score":round(m.score,3)} for m in matches],columns=["Graph A","Graph B","Alignment score"])
    st.dataframe(table,hide_index=True,width="stretch")
    na,nb,ea,eb=aligned_sets(a,b,matches)
    edges_data=[]
    for u,v in sorted(ea|eb):
        def name(x):
            return a.nodes[x[1]]["label"] if x[0]=="left" else b.nodes[x[1]]["label"]
        edges_data.append({"Source":name(u),"Target":name(v),"Status":"Shared" if (u,v) in ea and (u,v) in eb else "A only" if (u,v) in ea else "B only"})
    st.dataframe(pd.DataFrame(edges_data,columns=["Source","Target","Status"]),hide_index=True,width="stretch")
with tab2:
    st.subheader("Benchmark results")
    st.caption("Precomputed results from seed 42; rerun the command-line benchmark to regenerate. Sidebar controls affect the pair explorer only.")
    try:
        ar,comp,cl,pairs=benchmark_tables()
        manifest=json.loads((ROOT/"results/manifest.json").read_text())
    except FileNotFoundError:
        st.warning("Run python -m mindgraph.benchmark before opening experiments.");st.stop()
    c1,c2,c3=st.columns(3)
    c1.metric("Synthetic graphs",manifest["graph_count"])
    c2.metric("Noise regimes",len(manifest["noise_levels"]))
    c3.metric("Matching methods",len(manifest["methods"]))
    ordered=["low","medium","high"]
    st.plotly_chart(px.bar(ar,x="noise",y="alignment_f1",color="method",barmode="group",
                          category_orders={"noise":ordered},title="Micro-averaged node-alignment F1",range_y=[0,1]),width="stretch")
    comp=comp.assign(comparator=comp["method"]+" / "+comp["metric"])
    st.plotly_chart(px.bar(comp,x="noise",y="adjusted_rand_index",color="comparator",barmode="group",
                          category_orders={"noise":ordered},title="Family recovery: adjusted Rand index"),width="stretch")
    st.plotly_chart(px.bar(comp,x="noise",y="same_family_auc",color="comparator",barmode="group",
                          category_orders={"noise":ordered},title="Same-family similarity ROC AUC",range_y=[0,1]),width="stretch")
    h1,h2=st.columns(2)
    with h1:
        noise=st.selectbox("Heatmap noise",ordered)
    with h2:
        hm=st.selectbox("Heatmap alignment",manifest["methods"])
    p=pairs[(pairs.noise==noise)&(pairs.method==hm)]
    ids=sorted(set(p.left)|set(p.right))
    matrix=pd.DataFrame(np.eye(len(ids)),index=ids,columns=ids)
    for r in p.itertuples():
        matrix.loc[r.left,r.right]=matrix.loc[r.right,r.left]=r.edge_jaccard
    st.plotly_chart(px.imshow(matrix,zmin=0,zmax=1,color_continuous_scale="Teal",title="Pairwise edge-Jaccard similarity"),width="stretch")
    st.dataframe(ar,hide_index=True,width="stretch")
    st.dataframe(comp,hide_index=True,width="stretch")
    st.download_button("Download alignment metrics",ar.to_csv(index=False),"alignment.csv","text/csv")
    st.download_button("Download similarity metrics",comp.to_csv(index=False),"comparison.csv","text/csv")
with tab3:
    st.subheader("Synthetic graph collection")
    st.caption("Ground truth is used only to score methods; it is never passed into node matching.")
    selected=st.selectbox("Inspect sample",list(lookup),key="inspect")
    sample=lookup[selected]
    st.plotly_chart(graph_figure(sample.graph,sample.sample_id),width="stretch")
    st.json(graph_to_dict(sample.graph))
    st.download_button("Download this graph",json.dumps(graph_to_dict(sample.graph),indent=2),f"{selected}.json","application/json")
with tab4:
    st.subheader("Experimental protocol")
    st.markdown("""
- **Question:** Is graph comparison more robust to different labels when nodes are aligned before scoring?
- **Inputs:** three hand-authored relationship archetypes, perturbed labels/nodes/edges at three severity levels.
- **Assignment:** exact matching, character n-gram TF-IDF, optional pretrained Sentence-BERT, then Hungarian matching with dummy nodes.
- **Metrics:** node alignment precision/recall/F1; directed edge Jaccard; normalized alignment-based insert/delete edit proxy; directed WL label histograms; clustering ARI and same-family AUC.
- **Limitations:** synthetic families simplify real mental models, vocabulary is manually constructed, TF-IDF is transductive, thresholds fixed rather than tuned, alignment ignores structure, and edit proxy is not exact graph edit distance. No actual participant or clinical data. Human studies need ethics approval.
- **Reproduction:** see repository README and docs/technical_report.md. This is an independent educational research prototype; it is not affiliated with or endorsed by Fields Institute or HIVE Lab.
""")
