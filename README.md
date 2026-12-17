<!-- PROJECT SHIELDS -->
[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Available-blue.svg)](https://www.docker.com/)
[![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-017CEE.svg?logo=Apache%20Airflow&logoColor=white)](https://airflow.apache.org)
[![PyKEEN](https://img.shields.io/badge/PyKEEN-1.11.1-orange.svg)](https://pykeen.readthedocs.io)
[![RDKit](https://img.shields.io/badge/RDKit-2022.09.5-green.svg)](https://www.rdkit.org)
<!-- after the Zenodo release: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

## Overview

**pharmalink-kg** turns drug–disease relations extracted from drug labels into the released **PharmaLinkDB**
dataset and trains the reference link-prediction models on it. It:

- computes the two auxiliary relations: drug **structural similarity** (RDKit Tanimoto on PubChem structures) and
  disease **ontological similarity** (ancestor Jaccard within DO, ORDO or HPO);
- builds a multi-relational graph (*is indicated*, *is contraindicated* and the two similarity relations) and runs
  coverage-safe k-fold cross-validation with knowledge-graph embedding models (TransE, DistMult, ComplEx, RotatE,
  R-GCN) and ALS/BPR baselines;
- ranks candidate indications with a **contraindication veto**;
- packages a release: integrity checks, cross-validation folds, manifest, checksums and changelog (`tools/`).

The clinical relations come from [MedJsonify](https://github.com/matpato/MedJsonify)
([DOI 10.5281/zenodo.25065066](https://doi.org/10.5281/zenodo.25065066)), which extracts them from DailyMed labels.
pharmalink-kg also runs **standalone** on any drug–disease CSV files, and on the benchmark datasets
Hetionet, PharmacotherapyDB and MeDIC.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Key Features](#key-features)
3. [Technologies](#technologies)
4. [Data Sources & Ontologies](#data-sources--ontologies)
5. [Installation & Setup](#installation--setup)
6. [Usage Guide](#usage-guide)
7. [Building a Release](#building-a-release)
8. [Pipeline Workflow](#pipeline-workflow)
9. [Design Rationale](#design-rationale)
10. [Troubleshooting](#troubleshooting)
11. [Limitations](#limitations)
12. [AI-Assisted Development Disclaimer](#ai-assisted-development-disclaimer)
13. [License](#license)
14. [How to Cite](#how-to-cite)

---

## Project Structure

```
pharmalink-kg/
├── similarities/                    # Auxiliary relations
│   ├── drugs_similarity.py          # Drug structural similarity (largest organic fragment, Tanimoto >= 0.7)
│   ├── disease_similarity.py        # Disease ontological similarity (ancestor Jaccard >= 0.7)
│   ├── structural_similarity.py
│   ├── build_medic_drug_similarity.py
│   ├── pharmalink_ids.py            # Identifier forms (CURIE <-> form used in the input files)
│   ├── prepare_v3_inputs.py         # Test run of version 3 only (not used by the pipeline)
│   └── README_pharmalink.md
│
├── kge/                             # Knowledge-graph embedding pipeline
│   ├── kge_recommender.py           # Graph construction, coverage-safe CV, training, evaluation, veto
│   ├── veto_eval.py                 # Contraindication-veto evaluation
│   ├── diagnostic.py, diagnose_disease_similarity.py
│   ├── build_kg_mapping.py, apply_canonical_id_map.py, dedupe_drug_identities.py,
│   │   remove_denylisted_rows.py, find_matching_doid_release.py
│   └── __init__.py
│
├── benchmark/                       # Benchmark datasets in the same format
│   ├── build_hetionet_csv.py, build_pharmacotherapydb_csv.py, build_medic_csv.py
│   ├── build_indicated_contraindicated.py, canonicalize_ids.py, build_mondo_crossref_from_obo.py
│   ├── diagnose_benchmark_graphs.py, medic_overlap.py, veto_table.py
│
├── standalone/                      # Runs without Airflow
│   ├── run_pharmalink-kg.sh         # Steps 0-4 (benchmark inputs, similarity, KGE, names, plots)
│   ├── run_seeds.sh                 # Queue of seeded cross-validation runs over several datasets
│   ├── fetch_ontologies.sh          # Downloads the pinned ontology releases
│   ├── balance_check.sh
│   ├── input/                       # Inputs (not in Git)
│   ├── output/                      # Results (not in Git)
│   └── logs/                        # Run logs (not in Git)
│
├── integrated/                      # With MedJsonify + Apache Airflow
│   ├── airflow/dags/                # pharmalink_dag, similarity_dag, disease_similarity_dag, kge_dag
│   └── start.sh
│
├── tools/                           # Release building and validation (see tools/README.md)
├── maps_id/map_ids_to_names.py      # Identifiers -> names in result files
├── plots/plots.py
├── docs/release/                    # CHANGELOG.txt and the hand-written inputs of each entry
├── img/
├── Dockerfile, docker-compose.yml, requirements.txt
├── docker.sh, restart_airflow.sh, stop.sh, clean.sh
├── LICENSE
└── README.md
```

---

## Key Features

- **Separate clinical relations**: *is indicated* and *is contraindicated* link the same drug and disease entities
  and are never merged; a pair stated as both is kept as a contraindication only (veto).
- **Two-score inference**: the indication score ranks candidates; the contraindication score vetoes them
  independently, never blended into one number.
- **Auxiliary relations as training signal only**: similarity edges densify the graph; all metrics are computed on
  the clinical test triples.
- **Coverage-safe k-fold CV**: every entity appears in training in every fold; folds can be exported and are
  released with the dataset.
- **Pinned inputs**: ontology releases are pinned and checksummed; the same files are used for normalisation and
  similarity.
- **Reproducible release**: manifest with checksums of every file, integrity checks, dated changelog.
- **Containerised**: every step runs in the `pharmalink-kg` Docker image.

---

## Technologies

| Technology | Purpose |
|---|---|
| PyKEEN 1.11.1, PyTorch | KGE training and evaluation |
| RDKit 2022.09.5 | Molecular fingerprints |
| pronto 2.7.3 | Ontology parsing |
| implicit | ALS and BPR baselines |
| Apache Airflow | Orchestration (integrated mode, optional) |
| Docker | Containerisation |
| Python 3.11 | Core language |

---

## Data Sources & Ontologies

With MedJsonify, the clinical relations come from FDA prescription drug labels (DailyMed), with approval years
and routes from the Orange Book and Purple Book. Standalone, any drug–disease CSV files can be used.

| Ontology / vocabulary | Use |
|---|---|
| Disease Ontology (DOID) | Disease identifiers and ancestors |
| Human Phenotype Ontology (HP) | Clinical findings without a DO term |
| Orphanet Rare Disease Ontology (ORDO) | Rare diseases without a DO term |
| DrugBank vocabulary, ChEBI | Drug identifiers |
| PubChem | Structures (SMILES) for drug similarity |
| MONDO | Cross-references for the MeDIC benchmark |

The releases used for PharmaLinkDB version 3 are listed in its `manifest.json`.

---

## Installation & Setup

Prerequisites: Docker and Git.

```bash
git clone https://github.com/matpato/pharmalink-kg.git
cd pharmalink-kg
sudo docker build -t pharmalink-kg:latest .
bash standalone/fetch_ontologies.sh        # pinned ontology releases
```

No local Python environment is needed: every step runs in the image.

---

## Usage Guide

### Standalone

Put the clinical files in `standalone/input/dataset/`, or copy the MedJsonify export there with
`--from-medjsonify`, which also records their checksums. Then run the steps:

```bash
bash standalone/run_pharmalink-kg.sh --step all                 # 0 benchmark inputs, 1 similarity, 2 KGE, 3 names, 4 plots
bash standalone/run_pharmalink-kg.sh --step 1 --obo-file <doid.owl> --ordo-file <ORDO.owl> --hp-file <hp.owl>
bash standalone/run_pharmalink-kg.sh --step 2 --cv-k 5 --epochs 1200 --embedding-dim 64 --gpu 0 --seed 1
bash standalone/run_pharmalink-kg.sh --step 2 --benchmark medic    # also hetionet, pharmacotherapydb
```

Seeded runs over several datasets (settings as environment variables):

```bash
sudo bash -c 'CVK=5 EPOCHS=1200 GPU=0 DATASETS="pharmalinkdb medic" bash standalone/run_seeds.sh'
```

Results are written to `standalone/output/`.

### Integrated (MedJsonify + Airflow)

```bash
bash integrated/start.sh
```

Opens the Airflow UI at `http://localhost:8081`. Trigger `pharmalink_dag` to run MedJsonify ingestion, graph
export, similarity and KGE. Set the Airflow and Neo4j passwords in your local configuration; do not use the
defaults on a shared machine.

---

## Building a Release

The scripts in `tools/` check and package a release; each one has its Docker command at the top of the file, and
`tools/README.md` describes them all. From the repository root:

```bash
bash tools/run.sh make_changelog.py ...      # dated CHANGELOG entry and pair-level differences
bash tools/run.sh make_manifest.py ...       # manifest.json and SHA256SUMS (run last)
bash tools/run.sh verify_release.py release_v3
```

`tools/run.sh` runs a script in the image so that the files it writes belong to the user who runs it.

---

## Pipeline Workflow

```
 MedJsonify (DailyMed labels -> clinical triples, provenance, drug and disease tables)
                     │   or your own CSV files
                     ↓
 Step 0  benchmark inputs (Hetionet, PharmacotherapyDB, MeDIC)
 Step 1  similarity: drugs_similarity.py, disease_similarity.py   (pinned ontologies)
 Step 2  kge_recommender.py: graph, coverage-safe CV, models, veto evaluation, fold export
 Step 3  identifiers -> names
 Step 4  plots
                     ↓
 tools/  integrity checks, changelog, manifest, checksums  ->  Zenodo release
```

---

## Design Rationale

### Two-score inference

Indication and contraindication scores are **never blended**. The indication score ranks candidates; the
contraindication score vetoes them independently, as in clinical reasoning: a confident contraindication excludes
a pair however strong the positive evidence. The veto threshold is the p-th percentile (default 10th) of the
model's scores on known contraindications in the training set, so a candidate is vetoed only if it is at least as
plausible a contraindication as a documented one.

### Shared embedding space

Both clinical relations and the similarity relations share one entity embedding table; each relation has its own
scoring function. Similarity edges help low-degree drugs and diseases without entering evaluation.

### Evaluation choices

- **Per-relation metrics only**: pooled metrics would be dominated by the similarity triples.
- **Disease-restricted candidates**: tail prediction ranks diseases only, filtered.
- **Coverage-safe folds**: a minimal coverage set is kept in every training fold; entities with fewer than two
  triples in a clinical relation are removed before splitting.

### Ablation study

| Configuration | Removed relative to the full model |
|---|---|
| Full model | — |
| No drug similarity | *is structurally similar* |
| No disease similarity | *is ontologically similar* |
| No contraindication | *is contraindicated* (veto disabled) |
| No veto | veto disabled at inference only |
| Indication only | all relations except *is indicated* |

---

## Troubleshooting

1. **`PermissionError` on an output file.** The file was created by a container running as another user. Check it
   holds nothing you need, then `sudo chown -R $(id -u):$(id -g) <folder>`. Running tools through `tools/run.sh`
   avoids this.
2. **`ModuleNotFoundError: pronto` with `docker run -u`.** pronto is installed for the image user; use
   `tools/run.sh`, which handles this.
3. **Airflow permissions after a restart:**
   ```bash
   sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/input/ /opt/airflow/output/
   ```
4. **Output files not visible on the host.** Check the mounts with
   `sudo docker inspect airflow-webserver | grep -A3 "Mounts"`.
5. **Container name already in use:** `sudo docker rm airflow-webserver airflow-scheduler 2>/dev/null || true`.

---

## Limitations

- **Transductive models.** A drug or disease never seen in training cannot be scored.
- **No calibration.** KGE scores are not probabilities; the veto threshold is rank-based.
- **Label-derived relations.** The clinical relations are what the labels state, extracted by dictionary matching;
  see the PharmaLinkDB data descriptor for the measured extraction precision.
- **Clinical disclaimer.** Results are for research only and must not be used for medical decisions.

---

## AI-Assisted Development Disclaimer

Claude (Anthropic) was used as a writing and coding assistant. It drafted documentation and parts of the code,
including the release and validation scripts in `tools/` and changes to the similarity and KGE scripts, from
specifications written by the authors. The research questions, methods and design decisions are the authors'.
All code was reviewed, tested and run by the authors, who take full responsibility for it and for the results.

---

## License

MIT License — see `LICENSE`.

---

## How to Cite

Software (cite the version you used):

```bibtex
@software{pato2026pharmalinkkg,
  author    = {Pato, Matilde and Datia, Nuno and Pereira, Ana Carolina},
  title     = {pharmalink-kg},
  version   = {3.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX},
  url       = {https://github.com/matpato/pharmalink-kg}
}
```

Dataset: PharmaLinkDB, [doi:10.5281/zenodo.21384487](https://doi.org/10.5281/zenodo.21384487) (concept DOI; version 3: [doi:10.5281/zenodo.225335010][https://doi.org/10.5281/zenodo.2
5335010.]).