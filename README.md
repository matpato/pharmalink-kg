<div id="top"></div>

<!-- PROJECT LOGO -->
<br />
<div style="display: flex; align-items: center;">
    <div style="flex: 1;">
        <a href="https://isel.pt" target="_blank">
            <img src="./img/01_ISEL-Logotipo-RGB_Horizontal.png" alt="ISEL logo" style="width: 500px; height: auto;">
        </a>
    </div>
    <div style="flex: 3; text-align: left; padding-left: 20px;">
        <h3>pharmalink-kg</h3>
    </div>
</div>

<!-- PROJECT SHIELDS -->
<!--
*** I'm using markdown "reference style" links for readability.
*** Reference links are enclosed in brackets [ ] instead of parentheses ( ).
*** See the bottom of this document for the declaration of the reference variables
*** for contributors-url, forks-url, etc. This is an optional, concise syntax you may use.
*** https://www.markdownguide.org/basic-syntax/#reference-style-links
-->

[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Available-blue.svg)](https://www.docker.com/)
[![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-017CEE.svg?logo=Apache%20Airflow&logoColor=white)](https://airflow.apache.org)
[![Neo4j](https://img.shields.io/badge/Neo4j-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![NLTK](https://img.shields.io/badge/NLTK-3776AB?logo=python&logoColor=fff)](https://www.nltk.org)
[![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=fff)](https://pandas.pydata.org)
[![Website](https://img.shields.io/website-up-down-green-red/http/shields.io.svg)](https://shields.io/)



## Overview

A **knowledge-graph-embedding** pipeline for drug-disease relationship prediction. Builds a multi-relational graph from indication, contraindication, and structural similarity edges, trains KGE models (ComplEx, RotatE), and surfaces ranked recommendations with a contraindication veto.

*pharmalink-kg* works **standalone** with any source of drug-disease data, and integrates with [MedJsonify](https://github.com/matpato/MedJsonify) when a full FDA data ingestion pipeline is needed.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Key Features](#key-features)
3. [Technologies](#technologies)
4. [Data Sources & Ontologies](#data-sources--ontologies)
5. [Installation & Setup](#installation--setup)
6. [Usage Guide](#usage-guide)
7. [Pipeline Workflow](#pipeline-workflow)
8. [Design Rationale](#design-rationale)
9. [Key API](#key-api)
10. [Troubleshooting](#troubleshooting)
11. [AI-Assisted Documentation Disclaimer](#ai-assisted-documentation-disclaimer)
12. [Limitations](#limitations)
13. [License](#license)
14. [How to Cite](#how-to-cite)

---

## Project Structure

```
pharmalink-kg/
├── 01_similarities/          # Structural drug similarity (Tanimoto / RDKit)
│   └── structural_similarity.py  # Reads indicated.csv → writes similar.csv
│
├── 02_kge/                       # Knowledge graph embedding pipeline
│   └── kge_recommender.py        # Graph construction, training, CV, inference
│
├── standalone/               # Option A: no Airflow, no MedJsonify
│   ├── input/                # place your own CSVs here
│   |   ├── similar.csv               # Structural similarity pairs
│   │   ├── indicated.csv             # (drug, relation, disease) triples
│   │   └── contraindicated.csv       # (drug, relation, disease) triples
│   ├── output/               # results land here
│   │   ├── ablation_results.csv      # Cross-validation + ablation metrics
│   │   ├── recommendations.csv       # Top-k drug-disease recommendations
│   │   └── benchmark/
│   │       ├── kge_recommendations.csv  ← Hetionet results
│   │       └── kge_metrics.csv
│   └── run_pharmalink.sh             # builds image, runs similarity + KGE
│
├── integrated/               # Option B: with MedJsonify + Airflow
│   ├── airflow/              # Apache Airflow integration (optional)
│   │   └── dags/
│   │       ├── similarity_dag.py     # DAG: structural similarity task
│   │       ├── kge_dag.py            # DAG: KGE training and evaluation task
│   │       └── pharmalink_dag.py     # DAG: full pharmalink-kg pipeline
│   └── start.sh              # Full pipeline with Airflow + MedJsonify
│
├── Dockerfile                # shared by both
└── README.md
```

---

## Key Features

- **Two-score architecture**: indication score ranks candidates; contraindication score vetoes them independently — never blended into a single number
- **Multi-relational KGE**: ComplEx and RotatE handle many-to-many drug-disease   relations with shared entity embeddings across all relation types
- **Structural similarity**: Tanimoto fingerprint similarity via RDKit and ChEBI web service, used as an auxiliary graph-densification relation
- **Coverage-safe k-fold CV**: every entity appears in training in every fold; no orphaned entities, no data leakage
- **Ablation study**: systematic removal of graph components to measure each relation's contribution
- **Standalone or integrated**: works with any CSV source; optional MedJsonify integration for full FDA data ingestion
- **Containerized**: fully Dockerized with no host dependencies beyond Docker

---

## Technologies

| Technology | Purpose |
|---|---|
| PyKEEN | KGE model training and evaluation |
| PyTorch | Underlying deep learning backend |
| RDKit | Molecular fingerprint computation |
| implicit | ALS and BPR baseline recommenders |
| scikit-learn | Evaluation metrics |
| Neo4j | Graph database (used with MedJsonify) |
| Apache Airflow | Pipeline orchestration (optional) |
| Docker | Containerization |
| Python ≥ 3.11 | Core language |

---

## Data Sources & Ontologies

When used standalone, pharmalink-kg accepts any drug-disease CSV with columns `(drugs, relation, disease)`. When used with MedJsonify:

| Source | Description |
|---|---|
| DailyMed | FDA-approved drug labeling |
| Purple Book | FDA-licensed biological products |
| Orange Book | FDA-approved drug products |

### Ontologies

| Ontology | Acronym | Purpose |
|---|---|---|
| Disease Ontology | DOID | Human diseases |
| ChEBI | CHEBI | Chemical entities |
| Human Phenotype | HPO | Phenotypic features |
| Orphanet | ORDO | Rare diseases |

---

## Installation & Setup

### Prerequisites

- Docker
- Git

### Build the image

```bash
git clone https://github.com/matpato/pharmalink-kg.git
cd pharmalink-kg
sudo docker build -t pharmalink-kg:latest .
```

The Dockerfile clones MedJsonify internally and installs all dependencies - no local Python environment needed.

---

## Usage Guide

### Option A — Standalone (no Airflow, no MedJsonify)

Place your own `indicated.csv` and `contraindicated.csv` in `input/`:

```
input/indicated.csv        columns: drugs, relation, disease
input/contraindicated.csv  columns: drugs, relation, disease
```

Then run:

```bash
bash standalone/run_pharmalink.sh
```

Results appear in `output/`.

### Option B — With MedJsonify (copies FDA data automatically)

```bash
bash standalone/run_pharmalink.sh --from-medjsonify
```

This copies `indicated.csv` and `contraindicated.csv` from `../MedJsonify/04_database/output/` into `input/` and runs the full pipeline.

### Option C — Full pipeline with Airflow

```bash
bash integrated/start.sh
```

Opens Airflow UI at `http://localhost:8081` (admin / admin). Trigger `pharmalink_dag` to run the complete pipeline including MedJsonify data ingestion, Neo4j population, graph export, similarity, and KGE.

```
Neo4j UI → http://localhost:7475  (neo4j / testpassword)
```

After every restart, fix permissions before triggering DAGs:

```bash
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/jsonify/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/database/output/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/NER/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/input/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/output/
```

---

## Pipeline Workflow

```
┌─────────────────────────────────────────────────────────┐
│  Option B/C only: MedJsonify ingestion                  │
│  data_acquisition → converter → NER → neo4j_load        │
│                                    ↓                    │
│                            export_graph_to_csv          │
│                    indicated.csv + contraindicated.csv  │
└─────────────────────────┬───────────────────────────────┘
                          │  (Option A: bring your own CSVs)
                          ↓
            structural_similarity.py
                    similar.csv
                          ↓
              kge_recommender.py
                          │
              ┌───────────┼────────────┐
              ↓           ↓            ↓
     ablation_results  similar.csv  recommendations
         .csv                           .csv
```

---

## Design Rationale

### Two-score architecture

Indication and contraindication scores are **never blended** into a single number. The indication score ranks candidates; the contraindication score vetoes them independently. This mirrors clinical reasoning: a confident contraindication signal excludes a pair regardless of how strong the positive evidence is.

The veto threshold is calibrated from training data: `contraindication_threshold()` takes the p-th percentile of scores on known true contraindications. The default (10th percentile) is conservative — prefer false vetoes over false approvals.

### Shared embedding space

Both relations share one entity embedding table. The model learns a separate scoring function per relation, but drug and disease vectors are shared. Drug structural similarity edges (`shares_drug_class`) provide auxiliary signal that densifies the graph and improves embedding quality for low-degree drugs without contaminating the indication/contraindication evaluation.

### Evaluation choices

**Per-relation metrics only.** Pooled MRR across all relations is dominated by `shares_drug_class` (~80% of test triples, an easier task). Metrics are always reported per relation in isolation.

**Disease-restricted candidate set.** Ranking against every entity (drugs included) inflates task size and produces misleadingly low MRR. `evaluate_per_relation()` restricts candidates to disease entities and evaluates only the tail-prediction direction.

**Coverage-safe k-fold CV.** `coverage_safe_folds()` pins a minimal coverage set into every fold's training split. `filter_min_degree_signal_only()` applies degree filtering using only indication and contraindication edges so auxiliary similarity edges do not inflate drug degrees while starving disease nodes.

### Ablation study

Five configurations are evaluated systematically:

| Experiment | Relations | Veto |
|---|---|---|
| Full model | indicated + contraindicated + similarity | ✓ |
| No drug similarity | indicated + contraindicated | ✓ |
| No contraindication | indicated + similarity | ✗ |
| No veto | indicated + contraindicated + similarity | ✗ |
| Indication only | indicated | ✗ |

---

## Key API

`build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)`

Returns a `TriplesFactory` from three edge lists of `(drug_id, disease_id)` tuples. Node identifiers are arbitrary strings (CHEBI IDs, DOID IDs, drug names, etc.).

`train_recommender(tf, model_name, embedding_dim, num_epochs)`

Splits the graph 80/20 and trains a PyKEEN model. Returns a `TrainedRecommender` dataclass. Falls back to full-graph training if the split is not feasible.

`recommend_for_drug(rec, drug, candidate_diseases, veto_threshold, only_novel, top_k)`

Returns a DataFrame ranked by `indicated_score` with columns: `disease`, `indicated_score`, `contraindicated_score`, `vetoed`, `recommended`.

`cross_validate(tf, k, min_degree, models, relations, use_veto, ...)`

Returns mean ± std MRR, Hits@10, P@k, R@k, NDCG@k per relation and model across k coverage-safe folds. Includes ALS and BPR baselines on the same folds.

`evaluate_per_relation(rec, disease_ids)`

Returns per-relation MRR, Hits@10, AMRI, Z-MRR, P@k, R@k, NDCG@k on the held-out test split.

---

## Troubleshooting

1. Permission denied on mounted directories

After every container restart:

```bash
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/jsonify/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/database/output/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/NER/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/input/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/output/
```

2. UTF-8 encoding errors on CSV files

FDA Purple Book CSVs use Windows-1252 encoding. The pipeline handles this
automatically in `tasks.py` before calling `convert_all_files()`. No manual
intervention needed.

3. Neo4j empty after rebuild

Neo4j data persists in a Docker volume (`neo4j-data`). If empty after rebuild,
do not stop Neo4j — rerun only `medjsonify_dag` from the `load_to_neo4j` task
in the Airflow UI.

4. Output files not visible on host

Check which path is volume-mounted:

```bash
sudo docker inspect airflow-webserver | grep -A3 "Mounts"
```

Write output to the mounted path explicitly using `--output-dir`.

5. Module not found errors

All dependencies are installed in the Docker image. If a module is missing, add it to the `pip install` block in `Dockerfile` and rebuild:

```bash
sudo docker build -t pharmalink-kg:latest .
```

6. Container name already in use

```bash
sudo docker rm airflow-webserver airflow-scheduler 2>/dev/null || true
```

Then rerun `start.sh` steps 7 and 8 only (do not stop Postgres or Neo4j).

---

## Limitations

- **Transductive only.** Models learn embeddings by ID. A drug or disease never seen in training cannot be scored at inference time. Inductive models with molecular features are required for cold-start generalization.
- **No calibration.** KGE scores are not probabilities. The veto threshold is rank-calibrated within the model's own score distribution.
- **Metric variance.** On small graphs, variance across folds is high — always report mean ± std, never a single split number.
- **Clinical disclaimer.** Recommendations produced by this system are for research purposes only and must not be used for any medical decision.

---

## AI-Assisted Documentation Disclaimer

The scientific ideas, methodology, and code logic in this repository are entirely the work of the authors, who take full responsibility for their content, correctness, and any conclusions drawn from them. 

Claude (Anthropic) was used only as a writing aid to help draft and refine code comments, docstrings, and README text, based on prompts written by the authors. All prompts were authored by the project team, and all AI-generated text was reviewed, edited, and verified by a human author prior to being committed. 

AI assistance was limited to improving the clarity and readability of existing documentation — it did not originate the research idea, design decisions, or implementation choices, all of which remain the sole responsibility of the authors. 

---

## License

MIT License — see `LICENSE` for details.

---

## How to Cite

If you use pharmalink-kg in your research, please cite:

```bibtex
@software{pharmalink_kg2026,
  title  = {pharmalink-kg: Knowledge Graph Embedding for Drug-Disease Prediction},
  year   = {2025},
  author = {Matilde Pato, Carolina Pereira, Nuno Datia},
  url    = {https://github.com/matpato/pharmalink-kg}
}
```