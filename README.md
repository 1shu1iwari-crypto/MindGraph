# MindGraph

**Semantic alignment and comparison of AI mental models**

[![Open live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mindgraph-ashutosh.streamlit.app/)

**[Open MindGraph in your browser](https://mindgraph-ashutosh.streamlit.app/)** — free public interactive demo, no cloning or installation required. If the app has gone to sleep, use the wake button. Live exact-label and TF-IDF comparisons and precomputed Sentence-BERT results are available online.

MindGraph is an independent educational research prototype for comparing differently worded, directed diagrams of AI systems. It treats each diagram as a labelled graph, uses one-to-one matching to align concepts, and measures similarity before clustering related mental-model archetypes. The interactive explorer is built with Streamlit and Plotly.

> **Research integrity:** Every benchmark diagram is synthetic and generated from hand-authored archetypes. No real participants were recruited or studied. This is an AI-assisted implementation intended for learning, reproduction and extension; it is not an official Fields Institute or HIVE Lab project, nor a published paper.

![Alignment benchmark](docs/figures/alignment_f1.svg)

## Research question

Does semantic node matching make graph comparisons more robust when different descriptions use different words for similar concepts?

### Implemented capabilities

- 90 seeded synthetic directed graphs per benchmark, covering three conceptual archetypes and three controlled noise levels.
- Exact-label baseline, character n-gram TF-IDF, and optional pretrained Sentence-BERT embeddings (MiniLM-L6-v2).
- Hungarian assignment with dummy nodes, allowing unmatched concepts instead of forcing arbitrary matches.
- Directed edge Jaccard, normalized alignment-based edit proxy, and a directed Weisfeiler–Lehman feature kernel.
- Pairwise graph explorer, color-coded union overlays, matching scores, custom JSON input, heatmaps, clustering metrics and downloadable CSVs.
- Three-seed robustness benchmark, real measured results and automated tests.

## Quick start

Use Python 3.10–3.12. No API keys are required for the offline TF-IDF and exact-label modes.

```bash
git clone https://github.com/1shu1iwari-crypto/MindGraph.git
cd MindGraph
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard uses committed CSV results for its benchmark tab; comparison inputs can be changed independently. Select the **Pair comparison** tab for synthetic demos or paste your own small JSON graph with nodes and directed edges. Do not enter sensitive personal information.

**One-minute example (seed 42):** select `low-retrieval-00` and `low-retrieval-06` in Pair comparison. Exact normalized matching at threshold 0.99 finds 8 correspondences and an edge Jaccard of 0.643. Character TF-IDF at 0.30 aligns 9 correspondences (including “user” and “end user”) and gives 0.917. This is one illustrative synthetic pair, not a claim of generalization. The base installation runs both live matching methods; all three methods, including Sentence-BERT, remain available in the precomputed benchmark tab.

### Optional semantic matching

```bash
python -m pip install -r requirements-semantic.txt
python -m mindgraph.benchmark --methods exact tfidf sbert --seed 42 --per-family 10 --output results
python -m mindgraph.robustness --methods exact tfidf sbert --seeds 42 43 44 --output results
python -m mindgraph.figures
```

SBERT uses public pretrained model weights on first use, pinned to the revision in the manifest. No prompt is sent to a remote inference API; subsequent runs can use the cached model offline. On a CPU-only machine PyTorch's CPU wheel may reduce installation size. See [PyTorch installation](https://pytorch.org/get-started/locally/) and [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

For an entirely offline experiment (after installing base dependencies), run `python -m mindgraph.benchmark --methods exact tfidf --output results`. If you rerun only the base benchmark, rerun robustness and figures with matching methods; the committed semantic results will be replaced in your local folder.

## Results

Mean micro-averaged alignment F1 across seeds 42, 43 and 44 (90 graphs per seed):

| Noise | Exact label | Character TF-IDF | Sentence-BERT |
|:--|--:|--:|--:|
| Low | 0.861 | 0.899 | **0.905** |
| Medium | 0.493 | 0.599 | **0.652** |
| High | 0.438 | 0.486 | **0.516** |

Semantic embeddings recovered more true node correspondences while maintaining relatively high precision. However, better alignment did **not** guarantee successful graph clustering: with medium and high perturbation, ARI was generally near zero. TF-IDF sometimes achieved better family-level discrimination than SBERT. This failure is important evidence, not something to hide.

![Family recovery benchmark](docs/figures/family_recovery.svg)

Read the [technical report](docs/technical_report.md) for methodology, definitions, exact evaluation protocol, limitations and future directions. Raw per-pair measurements and the complete synthetic dataset are under `results/`.

## Repository layout

```
app.py                   Interactive Streamlit research explorer
mindgraph/data.py        Seeded synthetic data and JSON parser
mindgraph/alignment.py   Embeddings, matching and thresholds
mindgraph/similarity.py  Directed similarity and WL features
mindgraph/benchmark.py   Evaluation, clustering and result generation
mindgraph/robustness.py  Multi-seed experiment
mindgraph/figures.py     Regenerate charts from results
mindgraph/visualize.py   Plotly diagrams and overlays
tests/                   Algorithm and dashboard tests
results/                 Synthetic dataset, benchmark CSVs and manifest
docs/                    Technical report and charts
```

## Verification

```bash
python -m pytest -q
```

Tests cover reproducibility, blinded matching, directionality, unmatched nodes, threshold behavior, JSON validation, the benchmark and Streamlit's actual app entry point.

## Research references

1. Nobre et al. (2021). [reVISit: Looking Under the Hood of Interactive Visualization Studies](https://vcg.seas.harvard.edu/publications/20210501-revisit-looking-under-the-hood-of-interactive-visualization-studies).
2. Cutler et al. (2026). [ReVISit 2: A Full Experiment Life Cycle User Study Framework](https://doi.org/10.1109/TVCG.2025.3633896).
3. Shervashidze et al. (2011). [Weisfeiler–Lehman Graph Kernels](https://www.jmlr.org/papers/v12/shervashidze11a.html).
4. Reimers & Gurevych (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/).
5. [2027 Fields Undergraduate Summer Research Program](https://www.fields.utoronto.ca/activities/26-27/FUSRP), Project 05 (research motivation).
6. [NetworkX similarity](https://networkx.org/documentation/stable/reference/algorithms/similarity.html), [SciPy linear assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).

## Limitations

The dataset is not evidence about people's beliefs. It uses only three constructed archetypes, limited synonyms, and fixed perturbation/threshold rules. Results are exploratory and do not establish generalization. The current edit cost is an alignment-conditioned insert/delete proxy, not NP-hard minimum graph edit distance. Human research requires an appropriate ethics review and consent before collecting participant diagrams.
