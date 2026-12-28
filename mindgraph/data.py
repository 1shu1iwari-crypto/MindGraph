"""Seeded synthetic mental-model graphs. No participant data."""
from __future__ import annotations
from dataclasses import dataclass
import random
import networkx as nx

# Canonical concept keys are evaluation-only. Observed nodes have opaque IDs.
LABELS = {
    "user": ("user", "person using the system", "human operator", "end user"),
    "question": ("prompt", "user question", "query", "input instruction"),
    "assistant": ("AI assistant", "chatbot", "AI system", "intelligent assistant"),
    "answer": ("response", "generated answer", "output", "reply"),
    "feedback": ("feedback", "user rating", "human feedback", "correction signal"),
    "data": ("training data", "learning dataset", "training corpus", "example data"),
    "model": ("language model", "neural model", "trained model", "LLM"),
    "knowledge": ("knowledge base", "document store", "reference collection", "indexed documents"),
    "retrieve": ("retrieval", "document search", "information lookup", "search relevant sources"),
    "review": ("human review", "person checks answer", "manual verification", "human oversight"),
    "decision": ("decision", "final choice", "action selection", "judgment"),
    "rule": ("safety rules", "policy checks", "guardrails", "constraints"),
    "memory": ("conversation memory", "chat history", "previous context", "stored interactions"),
    "source": ("citations", "source references", "supporting evidence", "document links"),
    "error": ("error", "incorrect result", "mistake", "failure"),
}
# Deliberate shared core + differing causal assumptions; edges are directed.
COMMON = {("user","question"),("question","assistant"),("assistant","answer"),
          ("answer","user"),("user","feedback"),("feedback","assistant")}
FAMILIES = {
    "retrieval": COMMON | {("question","retrieve"),("knowledge","retrieve"),("retrieve","assistant"),
                            ("retrieve","source"),("source","answer"),("model","assistant")},
    "generative": COMMON | {("data","model"),("model","assistant"),("question","model"),
                             ("memory","model"),("model","answer"),("answer","error")},
    "human_control": COMMON | {("answer","review"),("rule","review"),("user","review"),
                                ("review","decision"),("review","assistant"),("decision","user")},
}
NOISE = {
    "low": (0.15, 0.04, 0.04, 0.00),
    "medium": (0.50, 0.12, 0.12, 0.07),
    "high": (0.85, 0.24, 0.24, 0.12),
}
@dataclass
class Sample:
    sample_id: str
    family: str
    noise: str
    graph: nx.DiGraph
    truth: dict[str, str]

def generate_dataset(seed: int = 42, per_family: int = 10) -> list[Sample]:
    """Generate independently perturbed graphs at three noise levels.

    Each family/noise cell has per_family samples; deterministic for fixed seed.
    Return truth mappings separately so matching cannot access category or IDs.
    """
    if per_family < 2:
        raise ValueError("per_family must be at least 2")
    rng = random.Random(seed)
    dataset = []
    for noise, (alias_p, drop_p, add_p, node_p) in NOISE.items():
        for family, edge_set in FAMILIES.items():
            for idx in range(per_family):
                concepts = sorted({x for e in edge_set for x in e})
                # Node deletion does not erase the whole shared core.
                kept = [c for c in concepts if c in {"user","question","assistant","answer"} or rng.random() >= node_p]
                if rng.random() < node_p:
                    distractors = sorted(set(LABELS) - set(kept))
                    if distractors:
                        kept.append(rng.choice(distractors))
                rng.shuffle(kept)
                ids = {c: f"v{j}" for j, c in enumerate(kept)}
                graph = nx.DiGraph()
                for c in kept:
                    label = rng.choice(LABELS[c][1:]) if rng.random() < alias_p else LABELS[c][0]
                    graph.add_node(ids[c], label=label)
                for u,v in sorted(edge_set):
                    if u in ids and v in ids and rng.random() >= drop_p:
                        graph.add_edge(ids[u],ids[v])
                # Add a bounded number of random spurious links.
                candidates = [(u,v) for u in kept for v in kept if u != v and (u,v) not in edge_set]
                for u,v in rng.sample(candidates, min(len(candidates), round(len(edge_set)*add_p))):
                    graph.add_edge(ids[u],ids[v])
                dataset.append(Sample(f"{noise}-{family}-{idx:02}", family, noise, graph,
                                      {opaque: c for c, opaque in ids.items()}))
    return dataset

def graph_to_dict(graph: nx.DiGraph) -> dict:
    return {"nodes":[{"id":n,"label":graph.nodes[n]["label"]} for n in graph],
            "edges":[{"source":u,"target":v} for u,v in graph.edges]}

def graph_from_dict(data: dict) -> nx.DiGraph:
    """Parse the documented JSON format; reject malformed or dangling edges."""
    graph = nx.DiGraph()
    if not isinstance(data,dict) or not isinstance(data.get("nodes"),list) or not isinstance(data.get("edges"),list):
        raise ValueError("Expected JSON object with nodes and edges lists")
    if len(data["nodes"]) > 100 or len(data["edges"]) > 1000:
        raise ValueError("Maximum 100 nodes and 1000 edges")
    for node in data["nodes"]:
        if not isinstance(node,dict) or not isinstance(node.get("id"),str) or not isinstance(node.get("label"),str):
            raise ValueError("Every node needs string id and label")
        if not node["id"].strip() or not node["label"].strip() or node["id"] in graph:
            raise ValueError("Node IDs must be unique and labels nonempty")
        graph.add_node(node["id"],label=node["label"])
    for edge in data["edges"]:
        if not isinstance(edge,dict) or edge.get("source") not in graph or edge.get("target") not in graph:
            raise ValueError("Edges must reference existing node IDs")
        if edge["source"] == edge["target"]:
            raise ValueError("Self-loops are not supported in this prototype")
        graph.add_edge(edge["source"],edge["target"])
    return graph
