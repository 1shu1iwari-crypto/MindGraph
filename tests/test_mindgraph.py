import json
import numpy as np
import networkx as nx
import pytest
from mindgraph.data import generate_dataset,graph_to_dict,graph_from_dict
from mindgraph.alignment import LabelEncoder,align,vocabulary
from mindgraph.similarity import edge_jaccard,edit_proxy,wl_features,wl_similarity,compare
from mindgraph.benchmark import run,truth_pairs,cluster_similarity

def make(labels,edges):
    g=nx.DiGraph()
    for node,label in labels.items():g.add_node(node,label=label)
    g.add_edges_from(edges)
    return g

def test_reproducible_dataset_and_truth_separate():
    a,b=generate_dataset(42),generate_dataset(42)
    assert len(a)==90
    assert [(s.sample_id,graph_to_dict(s.graph),s.truth) for s in a]==[(s.sample_id,graph_to_dict(s.graph),s.truth) for s in b]
    for s in a:
        assert set(s.truth)==set(s.graph.nodes)
        assert all(set(d)=={"label"} for _,d in s.graph.nodes(data=True))
        assert s.graph.is_directed()

def test_exact_matching_is_one_to_one_and_id_independent():
    a=make({"v0":"User","v1":"Prompt","v2":"answer"},[("v0","v1"),("v1","v2")])
    b=make({"v0":"answer","v1":"user","v2":"PROMPT"},[("v1","v2"),("v2","v0")])
    matches=align(a,b,LabelEncoder("exact",vocabulary([a,b])))
    assert len(matches)==3
    assert {m.left for m in matches}==set(a)
    assert {m.right for m in matches}==set(b)
    assert edge_jaccard(a,b,matches)==1
    assert edit_proxy(a,b,matches)==(0,0)
    assert wl_similarity(wl_features(a),wl_features(b))==pytest.approx(1)

def test_unmatched_nodes_and_direction_are_preserved():
    a=make({"0":"user","1":"prompt"},[("0","1")])
    b=make({"0":"user","1":"ocean"},[("0","1")])
    matches=align(a,b,LabelEncoder("exact",vocabulary([a,b])))
    assert len(matches)==1
    assert edge_jaccard(a,b,matches)==0
    assert edit_proxy(a,b,matches)[0]==4
    c=make({"0":"user","1":"prompt"},[("1","0")])
    m=align(a,c,LabelEncoder("exact",vocabulary([a,c])))
    assert edge_jaccard(a,c,m)==0
    assert wl_similarity(wl_features(a),wl_features(c))<1

def test_tfidf_matching_partial_strings():
    a=make({"a":"training dataset","b":"user"},[("b","a")])
    b=make({"x":"training data","y":"end user"},[("y","x")])
    pairs=align(a,b,LabelEncoder("tfidf",vocabulary([a,b])))
    assert {(m.left,m.right) for m in pairs}=={("a","x"),("b","y")}
    assert edge_jaccard(a,b,pairs)==1

def test_empty_graphs_and_invalid_input():
    a=nx.DiGraph()
    e=LabelEncoder("exact",[])
    assert align(a,a,e)==[]
    assert compare(a,a,[])["edge_jaccard"]==1
    with pytest.raises(ValueError):graph_from_dict({"nodes":[],"edges":[{"source":"a","target":"b"}]})
    with pytest.raises(ValueError):graph_from_dict({"nodes":[{"id":"a","label":"x"},{"id":"a","label":"y"}],"edges":[]})
    g=make({"a":"one","b":"two"},[("a","b")])
    assert graph_to_dict(graph_from_dict(graph_to_dict(g)))==graph_to_dict(g)

def test_threshold_and_collision():
    a=make({"a":"user","b":"user"},[])
    b=make({"x":"user"},[])
    assert len(align(a,b,LabelEncoder("exact",vocabulary([a,b]))))==1
    with pytest.raises(ValueError):align(a,b,LabelEncoder("exact",[]),1.1)

def test_benchmark_smoke(tmp_path):
    out=tmp_path/"run"
    ar,comp=run(seed=7,per_family=2,output=out)
    assert len(ar)==6 and len(comp)==15
    assert ar.alignment_f1.between(0,1).all()
    assert comp.same_family_auc.between(0,1).all()
    assert json.loads((out/"manifest.json").read_text())["graph_count"]==18
    assert len(json.loads((out/"dataset.json").read_text()))==18
    assert all((out/f).exists() for f in ["pairs.csv","alignment.csv","comparison.csv","clusters.csv"])

def test_clustering_with_three_families():
    s=np.array([[1,.9,.1,.1,.2,.2],[.9,1,.1,.1,.2,.2],[.1,.1,1,.9,.2,.2],[.1,.1,.9,1,.2,.2],[.2,.2,.2,.2,1,.9],[.2,.2,.2,.2,.9,1]])
    c=cluster_similarity(s)
    assert c[0]==c[1] and c[2]==c[3] and c[4]==c[5] and len(set(c))==3
