"""Directed edge similarity and a documented alignment-based edit proxy."""
from __future__ import annotations
from collections import Counter
import hashlib
import math
import networkx as nx
from .alignment import Match, normalize

def aligned_sets(a: nx.DiGraph,b: nx.DiGraph,matches: list[Match]):
    # Separate namespaces are critical for unrelated opaque IDs (e.g. v0).
    recode={m.right:("left",m.left) for m in matches}
    a_nodes={("left",v) for v in a}
    b_nodes={recode.get(v,("right",v)) for v in b}
    a_edges={(("left",u),("left",v)) for u,v in a.edges}
    b_edges={(recode.get(u,("right",u)),recode.get(v,("right",v))) for u,v in b.edges}
    return a_nodes,b_nodes,a_edges,b_edges

def edge_jaccard(a,b,matches) -> float:
    _,_,ea,eb=aligned_sets(a,b,matches)
    if not ea and not eb:
        # Empty edge sets alone contain no relationship evidence.
        return 1.0 if not a and not b else 0.0
    return len(ea & eb)/len(ea | eb)

def edit_proxy(a,b,matches) -> tuple[int,float]:
    """Unit-cost insert/delete operations following fixed label alignment.

    This is NOT exact graph edit distance; structure cannot revise assignment.
    Distance normalized by total number of nodes + edges across both graphs.
    """
    na,nb,ea,eb=aligned_sets(a,b,matches)
    cost=len(na ^ nb)+len(ea ^ eb)
    denom=len(na)+len(nb)+len(ea)+len(eb)
    return cost, cost/denom if denom else 0.0

def wl_features(graph: nx.DiGraph, iterations:int=2) -> Counter:
    """Directed WL subtree label histogram using distinct predecessor/successor bags.

    Exact normalized labels only: this is a structural+lexical comparator, not
    a semantic aligned kernel. Stable SHA256 digests avoid Python hash randomness.
    """
    colors={v:normalize(d["label"]) for v,d in graph.nodes(data=True)}
    feats=Counter((0,c) for c in colors.values())
    for k in range(1,iterations+1):
        colors={v:hashlib.sha256(repr((colors[v],
                    sorted(colors[u] for u in graph.predecessors(v)),
                    sorted(colors[u] for u in graph.successors(v)))).encode()).hexdigest()
                for v in graph}
        feats.update((k,c) for c in colors.values())
    return feats

def wl_similarity(x: Counter,y: Counter) -> float:
    denom=math.sqrt(sum(v*v for v in x.values())*sum(v*v for v in y.values()))
    return sum(v*y[k] for k,v in x.items())/denom if denom else float(not x and not y)

def compare(a,b,matches):
    cost,d=edit_proxy(a,b,matches)
    return {"edge_jaccard":edge_jaccard(a,b,matches),"edit_cost":cost,"edit_similarity":1-d,
            "wl_similarity":wl_similarity(wl_features(a),wl_features(b))}
