# Semantic node alignment for comparing AI mental model graphs

**MindGraph — independent synthetic-data experiment, December 2026**

## Abstract

Different descriptions of an AI system may express similar concepts with different labels. We constructed a controlled synthetic benchmark to examine the effect of semantic node alignment on directed graph comparison. Across three seeds, each comprising 90 graphs, we compared exact matching, character TF-IDF and pretrained Sentence-BERT with a one-to-one assignment followed by directed graph metrics. Mean alignment F1 improved from 0.493 (exact) to 0.652 (SBERT) at medium perturbation. Graph-family recovery remained weak under moderate and high noise. The experiments are reproducible and explicitly synthetic; they cannot support conclusions about actual users.

## 1. Motivation

The Fields 2027 Project 05 asks how people represent their understanding of AI systems as directed networks, and how those models can be aligned, compared and visualized. MindGraph isolates a small, computationally testable subproblem: how differing textual labels and structural perturbations affect matching and graph similarity.

## 2. Data and protocol

A directed graph G=(V,E) has a string label on each node, not necessarily unique. We define three illustrative archetypes (retrieval, generative, human-controlled) with a shared feedback/interaction core and different relationships. The generator draws alternate labels from a finite synonym/description vocabulary, randomly deletes some permissible nodes and edges, and adds spurious edges. The four central concepts are never removed. Ground-truth canonical concept keys are stored separately and never passed into the matcher; node IDs are shuffled opaque graph-local identifiers.

| Noise | Alternate-label probability | Edge removal probability | Extra-edge fraction | Noncore-node deletion probability |
|---|---:|---:|---:|---:|
| Low | .15 | .04 | .04 | .00 |
| Medium | .50 | .12 | .12 | .07 |
| High | .85 | .24 | .24 | .12 |

For each seed, we generated 10 graphs per family per noise level (90 graphs). We compared all 435 unordered pairs within each level (1,305 per seed per method). The three seeds (42, 43, 44) were chosen before the repetitions. The code uses deterministic random draws and sorted edge order. The model revision and package versions appear in `results/manifest.json`.

## 3. Methods

**Node similarity.** Exact labels use normalized string equality; character TF-IDF uses cosine similarity of 2–4 character n-grams (fit on the set of observed labels without truth keys); SBERT uses normalized, pretrained all-MiniLM-L6-v2 embeddings. Thresholds are fixed at .99, .30 and .55 respectively. No threshold was tuned to maximize reported results. TF-IDF is transductive because the unlabeled benchmark vocabulary is fit jointly; no prediction on unseen labels is claimed.

**Assignment.** Given similarity matrix S, maximize the sum of (S_ij − threshold) across one-to-one matched node pairs. Dummy nodes with zero utility allow concepts to remain unmatched. Retain only matches above threshold. The algorithm is SciPy's linear sum assignment solver. It does not inspect edges or canonical truth IDs.

**Directed edge Jaccard.** After remapping matched nodes into a common namespace, J=|E_A ∩ E_B|/|E_A ∪ E_B|. Unmatched nodes remain separate; directions matter. Empty edge sets provide no relationship evidence (both entirely empty graphs are a special case).

**Edit proxy.** The unit cost is |V_A △ V_B| + |E_A △ E_B| after fixed assignment. Normalize by the sum of both graphs' node and edge counts; similarity is one minus normalized cost. This is an interpretable alignment-conditioned edit proxy, not exact graph edit distance.

**Directed WL comparator.** Aggregate count features for zero through two refinement iterations. Each refinement hashes the current node color with separate sorted incoming and outgoing neighbor-color multisets. Compute normalized histogram inner product. The comparator starts from exact normalized observed labels and is independent of the assignment.

## 4. Evaluation

Ground-truth node correspondences are pairs sharing a canonical concept key. Pool TP, FP and FN across pairs within each regime; report micro precision, recall and F1. To assess whether a similarity function distinguishes true archetypes, report ROC AUC on same-family versus cross-family pairs. Use average-linkage agglomerative clustering of the precomputed dissimilarity 1−S into the known three clusters and compare with true family labels using adjusted Rand index (ARI). ARI of zero indicates agreement at chance in expectation. Descriptive means/standard deviations across seeds are not inferential confidence intervals; pair observations share graphs and are dependent.

## 5. Results

See the raw rows in `results/alignment.csv`, `results/comparison.csv`, and `results/pairs.csv` for seed 42, and `results/robustness_alignment.csv` and `results/robustness_comparison.csv` for all three seeds.

| Noise | Exact F1 mean ± SD | TF-IDF F1 mean ± SD | SBERT F1 mean ± SD |
|---|---:|---:|---:|
| Low | .861 ± .015 | .899 ± .008 | .905 ± .016 |
| Medium | .493 ± .027 | .599 ± .003 | .652 ± .020 |
| High | .438 ± .005 | .486 ± .016 | .516 ± .004 |

![Node matching](figures/alignment_f1.svg)

Semantic matching improved node recovery, with the largest gain over exact matching in medium noise (about 0.159 F1). High-noise F1 remained approximately 0.516, demonstrating substantial room for improvement.

For graph-family discrimination, mean AUC using the edit-proxy metric at medium noise was .659 (exact), .733 (TF-IDF), .716 (SBERT). At high noise it was .623, .674, and .663, respectively. Mean medium-noise ARI for these methods was .081, .109, and .029. The raw WL comparator reached .683 mean ARI under low noise, but only .027 under medium noise. Thus higher semantic alignment F1 need not correspond to better clusters.

![Family recovery](figures/family_recovery.svg)

## 6. Limitations and possible extensions

- Hand-authored aliases and archetypes are simplistic, and noise levels combine lexical and structural changes. Ablate each perturbation independently before attributing effects to one source.
- A text embedding may not know if two concepts serve the same role in a graph. Add neighborhood-aware alignment or joint assignment, and compare with a small exact GED benchmark.
- Clustering assumes the known number of groups. Investigate unknown-group methods, perturbation sensitivity, assignment thresholds and external datasets.
- The per-pair benchmark is small and synthetic; results should not be presented as population estimates or evidence that a method improves human reasoning.
- Transfer to real studies: use reVISit or another appropriate study framework to capture consented diagrams, obtain relevant ethics approval, pre-register a protocol, and score validity against independent human judgments. Do not treat the synthetic archetypes as correct mental models.

## 7. Reproducibility and accountability

All results are regenerated by the documented commands. The seed, generator, model revision, matching thresholds, raw data, metrics and plots are included. This independent prototype was created with AI assistance, and its author should independently reproduce the results and understand the algorithms before presenting or extending the work. It is not a publication or a completed user study.

See the references in [README](../README.md).
