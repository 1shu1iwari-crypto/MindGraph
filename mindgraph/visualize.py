"""Plotly graph/overlay rendering for interactive experiments."""
import networkx as nx
import plotly.graph_objects as go
from .similarity import aligned_sets

PALETTE={"shared":"#0f766e","left":"#2563eb","right":"#e76f51","unmatched":"#64748b"}

def _draw(nodes,edges,title):
    graph=nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from((u,v) for u,v,_ in edges)
    pos=nx.spring_layout(graph,seed=42,k=1.0) if graph else {}
    fig=go.Figure()
    # Stable spring layout with directed arrow annotations. Hover labels include status.
    for u,v,kind in edges:
        x0,y0=pos[u];x1,y1=pos[v]
        fig.add_annotation(x=x1,y=y1,ax=x0,ay=y0,xref="x",yref="y",axref="x",ayref="y",
                           showarrow=True,arrowhead=3,arrowsize=1.1,arrowwidth=1.6,
                           arrowcolor=PALETTE[kind],opacity=.75,standoff=16,startstandoff=16)
    for kind in ("shared","left","right","unmatched"):
        group=[n for n,d in nodes.items() if d["kind"]==kind]
        if not group:continue
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in group],y=[pos[n][1] for n in group],mode="markers+text",
                                 marker={"size":25,"color":PALETTE[kind],"line":{"color":"white","width":2}},
                                 text=[nodes[n]["label"] for n in group],textposition="bottom center",
                                 textfont={"size":11},name=kind.title(),hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(title=title,height=480,showlegend=True,margin=dict(l=12,r=12,b=12,t=55),
                      xaxis=dict(visible=False),yaxis=dict(visible=False),plot_bgcolor="#f8fafc",
                      paper_bgcolor="#ffffff",legend=dict(orientation="h",y=-.05))
    return fig

def graph_figure(graph,title,kind="left"):
    nodes={n:{"label":d["label"],"kind":kind} for n,d in graph.nodes(data=True)}
    return _draw(nodes,[(u,v,kind) for u,v in graph.edges],title)

def overlay_figure(a,b,matches):
    na,nb,ea,eb=aligned_sets(a,b,matches)
    by_left={m.left:m.right for m in matches}
    nodes={}
    for namespace,n in sorted(na | nb):
        key=(namespace,n)
        if key in na and key in nb:
            l=a.nodes[n]["label"];r=b.nodes[by_left[n]]["label"]
            label=l if l==r else f"{l} / {r}"
            kind="shared"
        elif namespace=="left":
            label=a.nodes[n]["label"];kind="left"
        else:
            label=b.nodes[n]["label"];kind="right"
        nodes[key]={"label":label,"kind":kind}
    edges=[(u,v,"shared" if (u,v) in ea and (u,v) in eb else "left" if (u,v) in ea else "right")
           for u,v in sorted(ea|eb)]
    return _draw(nodes,edges,"Aligned graph overlay")
