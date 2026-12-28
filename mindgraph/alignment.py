"""Label alignment independent of ground-truth concept IDs."""
from __future__ import annotations
from dataclasses import dataclass
import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

def normalize(label: str) -> str:
    return " ".join(re.findall(r"\w+", label.casefold()))

@dataclass
class Match:
    left: str
    right: str
    score: float

class LabelEncoder:
    """Comparison methods: exact; character n-gram TF-IDF; optional SBERT.

    TF-IDF fits the available unlabeled vocabulary (transductive, no truth).
    SBERT embeddings are pretrained; no model training occurs in MindGraph.
    """
    def __init__(self, method: str, labels: list[str], model: str = SBERT_MODEL):
        if method not in ("exact","tfidf","sbert"):
            raise ValueError("method must be exact, tfidf, or sbert")
        self.method = method
        self.labels = sorted({normalize(x) for x in labels})
        self.index = {s:i for i,s in enumerate(self.labels)}
        self.matrix = None
        if not self.labels or method == "exact":
            return
        if method == "tfidf":
            # Char n-grams handle variants/typos, not reliable deep synonymy.
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4), lowercase=False)
            try:
                x = vectorizer.fit_transform(self.labels)
                self.matrix = cosine_similarity(x)
            except ValueError: # punctuation-only labels
                self.matrix = np.eye(len(self.labels))
        else:
            from sentence_transformers import SentenceTransformer
            model_obj = SentenceTransformer(model, revision=SBERT_REVISION if model == SBERT_MODEL else None, trust_remote_code=False)
            vecs = model_obj.encode(self.labels, normalize_embeddings=True, show_progress_bar=False)
            self.matrix = np.clip(np.asarray(vecs) @ np.asarray(vecs).T, 0, 1)
    def scores(self, a: list[str], b: list[str]) -> np.ndarray:
        a,b = list(map(normalize,a)),list(map(normalize,b))
        if self.method == "exact":
            return np.asarray([[float(u==v and bool(u)) for v in b] for u in a]).reshape(len(a),len(b))
        # Encoder vocabulary covers the input graphs; fail clearly if not.
        if not a or not b:
            return np.zeros((len(a),len(b)))
        return self.matrix[np.ix_([self.index[x] for x in a],[self.index[y] for y in b])]

DEFAULT_THRESHOLD={"exact":0.99,"tfidf":0.30,"sbert":0.55}

def align(a: nx.DiGraph,b: nx.DiGraph, encoder: LabelEncoder, threshold: float | None = None) -> list[Match]:
    """Maximize total (similarity - threshold), with dummy assignments.

    Each node is matched at most once; unmatched nodes are allowed on either side.
    The assignment deliberately does not use graph structure or true IDs.
    """
    threshold=DEFAULT_THRESHOLD[encoder.method] if threshold is None else threshold
    if not 0<=threshold<=1:
        raise ValueError("threshold must be in [0,1]")
    aa,bb=list(a.nodes),list(b.nodes)
    if not aa or not bb:
        return []
    scores=encoder.scores([a.nodes[x]["label"] for x in aa],[b.nodes[x]["label"] for x in bb])
    n,m=len(aa),len(bb)
    utility=np.zeros((n+m,n+m))
    utility[:n,:m]=scores-threshold
    rows,cols=linear_sum_assignment(-utility)
    return [Match(aa[i],bb[j],float(scores[i,j]))
            for i,j in zip(rows,cols) if i<n and j<m and scores[i,j]>threshold]

def vocabulary(graphs) -> list[str]:
    return [d["label"] for graph in graphs for _,d in graph.nodes(data=True)]
