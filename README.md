<div id="top"></div>

<!-- PROJECT LOGO -->
<br>
<div style="display: flex; align-items: center;">
    <div style="flex: 1;">
        <a href="https://isel.pt" target="_blank">
            <img src="./img/01_ISEL-Logotipo-RGB_Horizontal.png" alt="ISEL logo" style="width: 600px; height: auto;">
        </a>
    </div>
   <br> 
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

Knowledge-graph-embedding recommender for drug–disease link prediction with contraindication-aware vetoing. Trains multi-relational KGE models (TransE / ComplEx / RotatE) on indication and contraindication edges, then ranks candidate diseases by indication score while hard-vetoing any pair whose contraindication score exceeds a data-calibrated threshold.

<!--div align="center">
  <img src="./img/airflow_orchestration.png" width="600" alt="Airflow Orchestration Diagram"/>
</div-->

## Table of Contents

1. [Project Structure](#project-structure)
2. [Key Features](#key-features)
3. [Technologies](#technologies)
4. [Data Sources & Ontologies](#data-sources--ontologies)
5. [Installation & Setup](#installation--setup)
6. [Usage Guide](#usage-guide)
7. [Pipeline Workflow](#pipeline-workflow)
8. [Troubleshooting](#troubleshooting)
9. [License](#license)
10. [How to Cite](#how-to-cite)

## Project Structure

The project is organized into several key modules, each responsible for specific aspects of the data processing pipeline:

```
pharmalink-kg/
├── img/                          # Images and documentation resources
├── airflow/                      # Apache Airflow configuration and DAG files
│   ├── dags/                     # DAG definition files
│   │   ├── utils/                # Utility functions for DAGs
│   │   │   ├── config.py
│   │   │   └── tasks.py  
│   │   ├── airflow.ini          # Airflow configuration
│   │   ├── converter_dag.py     # DAG for file conversion process
│   │   ├── create_user.py       # Script to create Airflow users
│   │   └── ner_dag.py           # DAG for Named Entity Recognition
│   
├── database/                    # Neo4j database integration
│   ├── knowledge_graph.py       # Knowledge graph implementation
│   ├── neo4j.ini                # Neo4j connection configuration
│   └── queries.md               # Example Neo4j queries
│   
├── sample/                      # Data acquisition and preprocessing
│   ├──           # Download files from URLs
│   ├──           # Extract files from archives
│   ├──           # Extract ZIP archives
│   └──           # Configuration for upload process
│   
├── main/                          
│   ├── __init__.py
│   ├── kg_recommender.py          # Core library: graph construction, training,
│                                  # evaluation, cross-validation, inference
│   ├── ******.py                  # Curated drug/disease dataset
│   ├── extend_kg.py               # Adds a drug-class similarity relation and
│                                  # demonstrates the multi-relation pipeline
│   ├── run_cv.py                  # 5-fold cross-validation with signal-aware
│                                  # degree filtering
│   ├──compare_recommenders.py    # KGE vs ALS vs BPR: Precision@k, Recall@k,
│                                 # NDCG@k, AUC-ROC, ROC curve plot
│   │   
│   ├── ontologies/                        # Ontology management
│   │   ├── data/                          # Processed ontology data files
│   │   └── scripts/                       # Shell scripts for ontology processing
│   ├── data/                              # Data files and outputs
│   │    ├── blacklists/                    # Entity blacklists
│   │    ├── entities/                      # Final NER output (by source type)
│   │    └── preprocessing/                 # Intermediate preprocessing results
│   └── tests/                              
│   
├── .env 
├── Dockerfile                   # Docker container definition
├── docker-compose.yml           # Docker Compose configuration
├── docker.sh                    # Script to build and run containers
├── setup.sh                     # Automated setup script to create all missing files
└── requirements.txt             # Python dependencies
```

## Key Features

- **Multi-format Data Processing**: Converts XML, CSV, and TXT files to standardized JSON format
- **Named Entity Recognition (NER)**: Extracts biomedical entities like drugs, diseases, and chemical compounds
- **Knowledge Graph Construction**: Creates a structured graph in Neo4j representing relationships between entities
- **Workflow Orchestration**: Uses Apache Airflow to manage and schedule the complete data pipeline
- **Containerized Deployment**: Packaged with Docker for easy deployment and environment consistency
- **Ontology Integration**: Leverages biomedical ontologies like ChEBI, Disease Ontology, and Orphanet

## Technologies

- **Apache Airflow**: Workflow orchestration and scheduling
- **Docker**: Containerization for deployment
- **PyKEEN** Python package designed to train and evaluate knowledge graph embedding models
- **PyTorch**: open-source deep learning library
- **Neo4j**: Graph database for knowledge representation
- **NLTK**: Natural Language Processing for text preprocessing
- **Pandas**: Data manipulation and transformation
- **Python ≥ 3.9**: Core programming language

## Data Sources and Ontologies

- DailyMed: FDA-approved drug labeling (time-based URLs)
- Purple Book: FDA-licensed biological products (time-based URLs)
- Orange Book: FDA-approved drug products (direct download)

### Supported Ontologies

| Ontology | Acronym | Purpose | Example Entities |
|----------|---------|---------|------------------|
| Disease Ontology | DOID | Human diseases | diabetes, asthma, cancer |
| ChEBI | CHEBI | Chemical entities | glucose, insulin, aspirin |
| Human Phenotype | HPO | Phenotypic features | fever, seizure, tremor |
| Orphanet | ORDO | Rare diseases | Niemann-Pick, Gaucher |


## Installation

GPU training is optional; all scripts run on CPU in a few minutes at the
dataset sizes included here.

### Prerequisites

- Docker and Docker Compose
- Git

### Setup

1. Clone the repository:
```bash
git clone https://github.com/your-username/MedJsonify.git
```

2. Navigate to the project directory:
```bash
cd MedJsonify
```

3. Grant execution permissions to the Docker script:
```bash
chmod +x docker.sh
```

4. Airflow Configuration:
the file is located at /dags/airflow.cfg. 
```ini
[USER]
username = admin
firstname = Admin
lastname = User
role = Admin
email = admin@example.com
password = admin
```


## Usage Guide

### Train a model and get recommendations

```python
from kg_recommender import (
    build_triples_factory, train_recommender, recommend_for_drug
)

indicated   = [("metformin", "type_2_diabetes"), ("ibuprofen", "osteoarthritis")]
contras     = [("ibuprofen", "peptic_ulcer_disease"), ("metformin", "severe_renal_impairment")]

tf  = build_triples_factory(indicated, contras)
rec = train_recommender(tf, model_name="ComplEx", embedding_dim=64, num_epochs=200)

recs = recommend_for_drug(rec, drug="metformin", candidate_diseases=["type_2_diabetes",
       "heart_failure", "severe_renal_impairment", "osteoarthritis"], top_k=5)
print(recs)
```

### Run the included demos

```bash
# Full pipeline on the curated dataset
python curated_dataset.py

# 5-fold cross-validation
python run_cv.py

# Head-to-head model comparison with ROC plot
python compare_recommenders.py

# Per-relation AMRI / Z-MRR for TransE vs ComplEx
python compare_models_per_relation.py
```

---

## Design rationale

### Two-score architecture

Indication and contraindication scores are **never blended** into a single
number. The indication score ranks candidates; the contraindication score
vetoes them independently. This mirrors clinical reasoning: a confident
contraindication signal excludes a pair regardless of how strong the
positive evidence is.

The veto threshold is calibrated from the training data:
`contraindication_threshold()` takes the *p*-th percentile of scores on
known true contraindications and treats that as the lower bound of
"plausible contraindication". The default percentile (10) is conservative —
prefer false vetoes over false approvals.

### Shared embedding space

Both relations share one entity embedding table. The model learns a
separate scoring function (translation vector, complex rotation, etc.) per
relation, but the drug and disease vectors are shared. Drug-class similarity
edges (`shares_drug_class`) provide an auxiliary signal that densifies the
graph and improves embedding quality for low-degree drugs without
contaminating the indication/contraindication evaluation.

### Evaluation choices

**Per-relation metrics only.** Pooled MRR across all relations is dominated
by `shares_drug_class`, which accounts for ~80% of test triples and is a
much easier task (near-clique membership). `compare_models_per_relation.py`
and `evaluate_per_relation_restricted()` report each relation in isolation.

**Disease-restricted candidate set.** Ranking the correct disease against
every entity in the graph (drugs included) inflates the task size and
produces misleadingly low MRR. `evaluate_per_relation_restricted()` restricts
candidates to disease entities and evaluates only the tail-prediction
direction, matching the actual inference use case.

**Coverage-safe k-fold CV.** `coverage_safe_folds()` pins a minimal coverage
set -- one triple touching every entity and every relation -- into every fold's
training split. This prevents orphaned entities in transductive models without
leaking any test triple into training. `filter_min_degree_signal_only()`
applies degree filtering using only indication and contraindication edges so
that auxiliary similarity edges do not inflate drug degrees while silently
starving disease nodes.

---

## Key API

### `build_triples_factory(indicated_pairs, contraindicated_pairs)`

Returns a `TriplesFactory` from two edge lists of `(drug_id, disease_id)` tuples.
Node identifiers are arbitrary strings.

### `train_recommender(tf, model_name, embedding_dim, num_epochs, ...)`

Splits the graph 80/20 and trains a PyKEEN model. Returns a
`TrainedRecommender` dataclass holding the model and all three split factories.

### `recommend_for_drug(rec, drug, candidate_diseases, veto_threshold, only_novel, top_k)`

Returns a DataFrame ranked by `indicated_score` with columns
`disease`, `indicated_score`, `contraindicated_score`, `vetoed`, `recommended`.
Set `only_novel=False` to include already-known pairs (useful for
sanity-checking that known indications rank highly).

### `cross_validate(tf, k, min_degree, model_name, ...)`

Returns a summary DataFrame of mean ± std MRR and Hits@10 per relation
across *k* coverage-safe folds.

### `evaluate_per_relation(rec)`

Returns a two-row DataFrame (one per relation) with MRR and Hits@10 on
the held-out test split.

---

## Extending the dataset

`big_data.py` is the canonical data source. Add entries to `INDICATIONS`,
`CONTRAINDICATIONS`, or `DRUG_SUBCLASSES` and re-run. All scripts import
`build_pairs()` from `big_data`, so no other file needs editing.

To substitute a real knowledge base (DrugBank, OMIM, SIDER):

```python
# Load your own edge lists, then:
from kg_recommender import build_triples_factory, train_recommender
tf = build_triples_factory(my_indicated_pairs, my_contraindicated_pairs)
rec = train_recommender(tf, model_name="RotatE", embedding_dim=128, num_epochs=500)
```

## Limitations and caveats

- **Transductive only.** These models learn embeddings by ID. A drug or disease
  that never appears in training has no vector and cannot be scored at inference
  time. For cold-start generalisation, inductive models with molecular or
  ontological features are required.
- **Synthetic data.** `big_data.py` was assembled for plausibility, not
  clinical accuracy. Do not use the recommendations produced from it for any
  medical purpose.
- **Small graph.** With ~110 drugs and ~60 diseases the dataset is a
  proof-of-concept. Metric variance across folds is high; interpret mean ± std
  accordingly.
- **No calibration.** KGE scores are not probabilities. The veto threshold is
  rank-calibrated within the model's own score distribution, not against any
  external reference.

## Troubleshooting

### Common Issues

#### 1. Ontology Processing Fails

**Symptom**: `ERROR: Missing script: process_ontology.sh`

**Solution**:
```bash
# Make scripts executable
chmod +x NER/ontologies/scripts/*.sh

# Or in Docker
docker-compose exec airflow chmod +x /opt/airflow/dags/NER/ontologies/scripts/*.sh
```

#### 2. Entity Extraction Returns Empty

**Symptom**: `No entities found` for known terms

**Diagnosis**:
```bash
# Check if lexicon files exist
ls -lh NER/ontologies/data/doid_*.txt

# Verify first few entries
head NER/ontologies/data/doid_word1.txt

# Test extraction manually
./NER/ontologies/scripts/extract_entities.sh "diabetes" doid ./NER/ontologies/data
```

**Solutions**:
- Reprocess ontology: `ner.update_ontology('doid')`
- Check text preprocessing isn't over-aggressive
- Verify lexicon name matches (e.g., 'doid' not 'do')

#### 3. DrugBank Matching Fails

**Symptom**: No `drugbank_id` in output

**Diagnosis**:
```python
from NER.ner_drugbank import load_drugbank_data, create_vocabulary

drugbank = load_drugbank_data('data/drugbank_vocabulary.csv')
vocab = create_vocabulary(drugbank)

print(f"Loaded {len(vocab)} drug names")
print(f"Sample: {list(vocab)[:10]}")
```

**Solutions**:
- Re-download DrugBank: Run `download_vocabulary_task()`
- Lower similarity threshold: `get_drug_info(query, drugbank, vocab, thresh=0.75)`
- Check drug name normalization

#### 4. Neo4j Connection Refused

**Symptom**: `ServiceUnavailable: Unable to retrieve routing information`

**Solution**:
```bash
# Check Neo4j status
docker-compose ps neo4j

# Restart Neo4j
docker-compose restart neo4j

# Check logs
docker-compose logs neo4j

# Verify connection
docker-compose exec airflow python -c "
from neo4j import GraphDatabase
driver = GraphDatabase.driver('bolt://neo4j:7687', auth=('neo4j', 'testpassword'))
driver.verify_connectivity()
print('Connected!')
"
```

#### 5. Airflow Tasks Fail with Import Error

**Symptom**: `ModuleNotFoundError: No module named 'NER'`

**Solution**:
```bash
# Check PYTHONPATH in docker-compose.yml
# Should include: PYTHONPATH: "/opt/airflow/dags:/opt/airflow/dags/jsonify/src"

# Restart container
docker-compose restart airflow

# Or add to task:
import sys
sys.path.insert(0, '/opt/airflow/dags/NER')
```

### Performance Optimization

#### Slow NER Processing

**Optimize ontology files**:
```bash
# Remove very common/generic terms from lexicons
grep -v "^the\|^a\|^an" doid_word1.txt > doid_word1_filtered.txt

# Limit to high-confidence matches
# Edit extract_entities.sh: MIN_WORD_LENGTH=4
```

**Increase parallelism**:
```python
# In ner_entities_batch.py
with ThreadPoolExecutor(max_workers=8) as executor:  # Default: 4
    executor.map(process_file_in_batch, files_to_process)
```

#### Memory Issues

**Reduce batch size**:
```ini
# In bioner.ini
[SAMPLE]
splitedSize = 500  # Default: 1000
```

**Process fewer ontologies**:
```ini
[ONTO]
active_lexicons = doid, chebi  # Remove hp, ordo if not needed
```

### Debugging Tips

1. **Check Logs**:
   ```bash
   # Airflow task logs
   docker-compose logs airflow | grep ERROR
   
   # View specific task log in Airflow UI
   # DAG → Task → Log
   ```

2. **Test Components Individually**:
   ```bash
   # Test ontology processing
   ./NER/ontologies/scripts/process_ontology.sh test.owl ./data
   
   # Test entity extraction
   ./NER/ontologies/scripts/extract_entities.sh "test text" doid ./data
   
   # Test preprocessing
   python -c "
   from NER.Biomedical_preprocessing import BiomedicalPreprocessor
   p = BiomedicalPreprocessor()
   print(p.preprocess_text('Test with DM and HTN'))
   "
   ```

3. **Enable Debug Mode**:
   ```bash
   # For shell scripts
   export DEBUG=1
   ./extract_entities.sh "diabetes" doid ./data
   
   # For Python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

---

## Appendix

### Ontology URLs Reference

| Ontology | URL | Size | Entities |
|----------|-----|------|----------|
| DOID | http://purl.obolibrary.org/obo/doid.owl | ~40MB | ~10,000 |
| ChEBI | http://purl.obolibrary.org/obo/chebi/chebi_lite.owl | ~200MB | ~100,000 |
| HPO | http://purl.obolibrary.org/obo/hp.owl | ~50MB | ~16,000 |
| ORDO | https://www.orphadata.com/data/ontologies/ordo/last_version/ORDO_en_4.8.owl | ~100MB | ~9,000 |

### Shell Script Parameters

#### `process_ontology.sh`

```bash
Usage: ./process_ontology.sh <ontology_file> [output_dir]

Examples:
  ./process_ontology.sh doid.owl data/
  ./process_ontology.sh chebi.owl data/
```

**Configuration Variables**:
- `MIN_ENTITY_SIZE_ALPHA=3`: Minimum alphabetic characters
- `MAX_ENTITY_SIZE_DIGIT=5`: Maximum consecutive digits
- `REMOVE_OBSOLETE=1`: Remove obsolete concepts

#### `extract_entities.sh`

```bash
Usage: ./extract_entities.sh [--no-uri] <text> <lexicon_name> [data_dir]

Options:
  --no-uri, -u, -U    Output only START, END, and ENTITY (no URI)

Examples:
  ./extract_entities.sh 'diabetes mellitus' doid data/
  ./extract_entities.sh --no-uri 'aspirin' chebi data/
  DEBUG=1 ./extract_entities.sh 'test' doid data/  # Debug mode
```

**Configuration Variables**:
- `USE_STOPWORDS=1`: Enable stopword filtering
- `MIN_WORD_LENGTH=3`: Minimum word length to match
- `DEBUG=0`: Debug output (set to 1 for verbose logging)


## License

This project is licensed under the MIT License - see the LICENSE file for details.

## How to Cite

If you use **pharmalink-kg** in your research, please cite it as follows:

```
@conference{,
    author = Ana Carolina Pereira, Matilde Pato and Nuno Datia,
    booktitle = ,
    title = ,
    year = 2025
}
```

---

<div align="center">
  <p> </p>
</div>

---

*Last Updated: June 23, 2026*