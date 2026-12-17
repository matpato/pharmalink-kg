###############################################################################
#                                                                             #
# @file: kge_recommender.py                                                   #
# @description: Knowledge-Graph-Embedding recommender for drug-disease data.  #
#                                                                             #
#               Both a single LOO, 80/20 split and k-fold cross-validation    #
#               are always run:                                               #
#                 - LOO    -> leave-one-out                                   #
#                 - 80/20  -> produces the usable TrainedRecommender model    #
#                 - CV     -> produces robust per-relation MRR / Hits@{5,10}  #
#                            (mean ± std across folds) for reporting          #
# Core idea
# ---------
# Both relations live in the same multi-relational graph and share entity
# embeddings for drugs and diseases. The model (TransE / ComplEx / RotatE)
# learns one scoring function per relation. At inference time we never blend
# the two scores into a single number -- we use the indication score to RANK
# candidates, and the contraindication score to VETO them. This mirrors how
# the underlying clinical evidence actually works: a confident contraindication
# should exclude a pair regardless of how strong the positive signal is.
#                                                                             #
# @date: October 2026                                                         #
# @version: 2.1                                                               #
#                                                                             #
# (author: Matilde Pato & Carolina Pereira)                                   #
#                                                                             #
#  python3 kg_recommender.py --output-dir ./my_results                        #
# Train KGE and evaluate
# sudo docker exec airflow-webserver python3 /opt/airflow/dags/kge/kge_recommender.py \
#  --input-dir /opt/airflow/dags/database/output --output-dir ./my_results 
###############################################################################

from __future__ import annotations
import os
os.environ["TORCH_MAX_MEM_QUIET"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from pykeen.evaluation import RankBasedEvaluator
from pykeen.pipeline import pipeline
from pykeen.predict import predict_target
from pykeen.triples import TriplesFactory

import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
from pykeen.triples.splitting import _get_cover_deterministic

import warnings
import logging
import csv as _csv
import re

if os.environ.get("PHARMALINK_DETERMINISTIC") == "1":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# W1 (Oct 2026): header detection fixed. PHARMALINK_LEGACY_HEADER=1 restores the
# old behaviour (first row of every file always treated as a header), only to
# reproduce models trained before the fix.
LEGACY_HEADER = os.environ.get("PHARMALINK_LEGACY_HEADER") == "1"

# suppress PyTorch and PyKEEN CPU warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*pin_memory.*")
logging.getLogger("pykeen.utils").setLevel(logging.ERROR)
logging.getLogger("torch_max_mem.api").setLevel(logging.ERROR)
logging.getLogger("pykeen.evaluation.evaluator").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------- #
# Relation labels -- these strings are what PyKEEN indexes; keep them stable.
# ---------------------------------------------------------------------------- #

INDICATED          = "is_indicated"
CONTRAINDICATED    = "is_contraindicated"
DRUG_SIMILAR_TO    = "is_structurally_similar"   # drug-drug, auxiliary
DISEASE_SIMILAR_TO = "is_disease_similar"        # disease-disease, auxiliary

DISEASE_MODIFYING = "is_disease_modifying"
SYMPTOMATIC = "is_symptomatic"
# Hetionet CpD (palliates) is mapped to SYMPTOMATIC: Hetionet derived CpD from
# PharmacotherapyDB's symptomatic label, so the two share one semantics.

AUXILIARY_RELATIONS = frozenset({DRUG_SIMILAR_TO, DISEASE_SIMILAR_TO})
CLINICAL_RELATIONS  = frozenset({INDICATED, CONTRAINDICATED,
                                 DISEASE_MODIFYING, SYMPTOMATIC})

# Each relation declares its file and its provenance. Files derived from
# Hetionet also declare the metaedge they must contain; the loader rejects
# any mismatch. A dataset has a veto relation only if it carries a native
# contraindication relation from a safety source.
BENCHMARK_CONFIGS = {
    "hetionet": {
        "schema": "binary",
        # Hetionet v1.0 has no contraindication metaedge. Its CpD (palliates)
        # edges are loaded as is_symptomatic: Hetionet derived CpD from
        # PharmacotherapyDB's symptomatic label. Evaluated, never used as a veto.
        "second_relation": SYMPTOMATIC,
        "files": {
            "indicated_csv": "hetionet_indicated.csv",              # CtD (treats)
            "symptomatic_csv": "hetionet_symptomatic.csv",          # CpD (palliates)
            "drug_similar_csv": "hetionet_compound_sim.csv",
            "disease_similar_csv": "hetionet_disease_sim.csv",
        },
    },
    "medic": {
        "schema": "binary",
        "second_relation": CONTRAINDICATED,
        "files": {
            "indicated_csv": "medic_indicated.csv",
            "contraindicated_csv": "medic_contraindicated.csv",
            "drug_similar_csv": "medic_compound_sim.csv",
            "disease_similar_csv": "medic_disease_sim.csv",
        },
    },
    "pharmacotherapydb": {
        "schema": "graded",  # disease_modifying / symptomatic (no contraindication)
        "files": {
            "modifying_csv": "pharmacotherapydb_dm.csv",
            "symptomatic_csv": "pharmacotherapydb_sym.csv",
            # No contraindication relation. PharmacotherapyDB's NOT category is
            # absence of benefit, not harm. A Hetionet-derived file was borrowed
            # here until Oct 2026; it held CpD (palliates) pairs, i.e. this
            # dataset's own symptomatic pairs, and was removed (W1).
            "drug_similar_csv": "pharmacotherapydb_compound_sim.csv",
            "disease_similar_csv": "pharmacotherapydb_disease_sim.csv",
        },
    },
}

ROOT_TERMS = {
    "DOID:4", "DOID_4", # Disease
    "Orphanet_377788",  # "Disease"
    "Orphanet_377789",  # "Malformation syndrome"
    "Orphanet_377790",  # "Biological anomaly"
    "Orphanet_377791",  # "Morphological anomaly"
    "Orphanet_377792",  # "Clinical syndrome"
    "Orphanet_377793",  # "Particular clinical situation in a disease or syndrome"
}

K_VALUES = (5, 10)

# ---------------------------------------------------------------------------- #
# 1. Load pairs from medjsonify CSVs
# ---------------------------------------------------------------------------- #

def remove_root_term(df: pd.DataFrame, disease_col: str = "disease", root_id: str = "DOID:4") -> pd.DataFrame:
    """
    Drop any row referencing the Disease Ontology root node (DOID:4).
    DOID:4 denotes the generic concept of 'disease' and its presence in
    extracted triples signals a failed normalisation, not a real mapping
    (see Dataset Statistics, sec:dataset_statistics).
    """
    before = len(df)
    filtered = df[df[disease_col] != root_id].reset_index(drop=True)
    removed = before - len(filtered)
    if removed:
        print(f"Removed {removed} rows referencing root term {root_id}")
    return filtered

def _has_header(path: str) -> bool:
    """A first row is a header if neither of its first two cells contains a
    digit. Every identifier used here contains one (DB00997, DOID:3312,
    CHEBI_136007, Orphanet_558); column names do not (drug, disease, diseaseA)."""
    with open(path, newline="") as f:
        first = next(_csv.reader(f), [])
    cells = [c.strip() for c in first[:2]]
    return bool(cells) and not any(re.search(r"\d", c) for c in cells)


def _read_drug_disease_csv(path: str) -> pd.DataFrame:
    """
    Read a drug-disease CSV with or without a header, with or without a
    relation column. Returns a DataFrame with exactly two columns: drugs, disease.
    (Before Oct 2026 the first row was always taken as a header, so files
    without one lost their first pair.)
    """
    header = 0 if (LEGACY_HEADER or _has_header(path)) else None
    df = pd.read_csv(path, header=header)

    if df.shape[1] == 3:
        df = df.iloc[:, [0, 2]]
    elif df.shape[1] > 3:                      # e.g. *_labeled.csv: keep the ID columns
        df = df.iloc[:, [0, 1]]

    if df.shape[1] != 2:
        raise ValueError(
            f"{path}: expected 2 or 3 columns, got {df.shape[1]}. "
            "File must be (drug, disease) or (drug, relation, disease)."
        )

    df.columns = ["drugs", "disease"]

    before = len(df)
    df = df[~df["disease"].astype(str).isin({"DOID:4", "DOID_4"})].reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"{path}: removed {removed} row(s) referencing DO root term DOID:4")

    return df

def _read_similarity_csv(path: str) -> pd.DataFrame:
    """
    Read CSVs and return (indicated, contraindicated, similar, disease_similar) pairs.
    All similarity CSVs are expected to have a header row.
    Similarity pairs are deduplicated -- (A,B) and (B,A) are treated as the same.
    """
    if LEGACY_HEADER:                          # pre-Oct-2026 heuristic
        peek = pd.read_csv(path, nrows=1, header=None)
        has_header = isinstance(peek.iloc[0, 0], str) and not peek.iloc[0, 0].replace("_","").replace(":","").isdigit()
    else:
        has_header = _has_header(path)
    df = pd.read_csv(path, header=0 if has_header else None)

    # keep only first two columns — drops tanimoto/morgan if present
    df = df.iloc[:, :2]
    df.columns = ["drugsA", "drugsB"]
    return df

def _read_pairs(path: str) -> list[tuple[str, str]]:
    """Directed drug-disease pairs -- keep as-is."""
    df = _read_drug_disease_csv(path)
    return list(zip(df.iloc[:, 0], df.iloc[:, 1]))


def _read_pairs_deduped(path: str) -> list[tuple[str, str]]:
    """Undirected pairs -- keep only canonical (A,B) where A <= B."""
    df = _read_similarity_csv(path)
    seen  = set()
    pairs = []
    dropped = 0          
    for a, b in zip(df.iloc[:, 0], df.iloc[:, 1]):
        a, b = str(a), str(b)
        if a in ROOT_TERMS or b in ROOT_TERMS:
            dropped += 1
            continue
        key  = (min(a, b), max(a, b))
        if key not in seen:
            seen.add(key)
            pairs.append((a, b))
    if dropped:
        print(f"  {path}: dropped {dropped} row(s) referencing a root term (e.g. DOID:4)")
    return pairs

def load_symmetric_pairs(path: str) -> list[tuple[str, str]]:
    """
    Canonical undirected pairs from disk, expanded to both directions
    for KGE training -- TransE/RotatE need both (A,sim,B) and (B,sim,A)
    as explicit triples to represent an undirected relation; ComplEx/
    DistMult tolerate it redundantly. See rationale in disease_similar
    write-up.
    """
    canonical = _read_pairs_deduped(path)
    return canonical + [(b, a) for a, b in canonical]


def load_pairs_from_csvs(
    indicated_csv: str,
    contraindicated_csv: str | None,
    drug_similar_csv: str,
    disease_similar_csv: str | None = None,
    symmetrize_similarity: bool = True,
) -> tuple[list, list, list, list]:
    """
    Read CSVs and return (indicated, contraindicated, drug_similar, disease_similar) pairs.
    Handles both primary dataset (with header) and Hetionet (no header) formats.
    Similarity pairs are deduplicated -- (A,B) and (B,A) are treated as the same.
    """
    indicated_pairs       = _read_pairs(indicated_csv)
    contraindicated_pairs = _read_pairs(contraindicated_csv) if contraindicated_csv else []
    drug_similar_pairs    = load_symmetric_pairs(drug_similar_csv)
    disease_similar_pairs = (
        load_symmetric_pairs(disease_similar_csv)
        if disease_similar_csv and Path(disease_similar_csv).exists() else []
    )
    # load_symmetric_pairs already returns both directions. The reverses used
    # to be added a second time here; build_triples_factory removed the
    # duplicates, so this never changed a result. `symmetrize_similarity` is
    # kept only so existing calls still work.

    return indicated_pairs, contraindicated_pairs, drug_similar_pairs, disease_similar_pairs


def load_graded_pairs_from_csvs(
    modifying_csv: str,
    symptomatic_csv: str,
    contraindicated_csv: str | None,
    drug_similar_csv: str,
    disease_similar_csv: str | None = None,
) -> tuple[list, list, list, list, list]:
    """
    Read CSVs for the graded (PharmacotherapyDB-style) schema and return
    (modifying, symptomatic, contraindicated, similar, disease_similar) pairs.
    Disease-modifying and symptomatic stay as separate directed relations
    (see rank_relations in run()); contraindication is still expected from
    a safety source (DrugCentral/FAERS), not PharmacotherapyDB's own NOT
    category. Reuses the exact same row-parsing/header-detection logic as
    load_pairs_from_csvs via _read_pairs / load_symmetric_pairs.
    """
    modifying_pairs        = _read_pairs(modifying_csv)
    symptomatic_pairs      = _read_pairs(symptomatic_csv)
    contraindicated_pairs  = _read_pairs(contraindicated_csv) if contraindicated_csv else []
    drug_similar_pairs     = load_symmetric_pairs(drug_similar_csv)
    disease_similar_pairs = (
        load_symmetric_pairs(disease_similar_csv)
        if disease_similar_csv and Path(disease_similar_csv).exists() else []
    )
    return modifying_pairs, symptomatic_pairs, contraindicated_pairs, drug_similar_pairs, disease_similar_pairs


_SEP = re.compile(r"^([A-Za-z]+)[:_]")


def check_graph(relation_pairs: dict, clinical: list,
                copy_threshold: float = 0.5, min_shared: int = 20) -> None:
    """
    Stop if an identifier appears in both the ':' and '_' form (e.g. DOID:3312
    and DOID_3312 would become two separate nodes), or if two clinical
    relations share most of their pairs (a copied relation). Genuine small
    overlaps, e.g. pairs both indicated and contraindicated, are reported.
    """
    ents = {str(x) for pairs in relation_pairs.values() for p in pairs for x in p}
    seen: dict[str, str] = {}
    split = []
    for e in sorted(ents):
        key = _SEP.sub(lambda m: m.group(1) + ":", e, count=1)
        if key in seen and seen[key] != e:
            split.append((seen[key], e))
        seen[key] = e
    if split:
        raise ValueError(f"{len(split)} identifier(s) appear in both ':' and '_' form, "
                         f"e.g. {split[:3]}. Canonicalize the inputs first.")

    for i, a in enumerate(clinical):
        for b in clinical[i + 1:]:
            sa, sb = set(relation_pairs[a]), set(relation_pairs[b])
            shared = len(sa & sb)
            if not shared:
                continue
            frac = shared / min(len(sa), len(sb))
            msg = f"{shared} pair(s) are both {a} and {b} ({frac:.1%} of the smaller relation)"
            if frac > copy_threshold and shared >= min_shared:
                raise ValueError(msg + " -- one relation looks like a copy of the other.")
            print("Note:", msg)


# ---------------------------------------------------------------------------- #
# 2. Build the knowledge graph
# ---------------------------------------------------------------------------- #

def build_triples_factory(
   relation_pairs: dict[str, Iterable[tuple[str, str]]],
) -> TriplesFactory:
    """
    Combine any number of (head, tail) edge lists into a single labeled
    knowledge graph, one relation per dict entry.
    """
    rows = []
    for relation, pairs in relation_pairs.items():
        for head, tail in pairs:
            rows.append((str(head), relation, str(tail)))

    if not rows:
        raise ValueError("No triples provided.")

    # check and remove duplicates
    total_before = len(rows)
    # sorted, not list(set(...)): set order depends on Python's per-process
    # string hashing, which made triple order -- and therefore the CV folds --
    # differ from run to run.
    rows_unique = sorted(set(rows))
    duplicates = total_before - len(rows_unique)
    if duplicates > 0:
        print(f"WARNING: removed {duplicates} duplicate triples "
              f"({total_before} → {len(rows_unique)})")
    else:
        print(f"No duplicate triples found ({total_before} total)")

    return TriplesFactory.from_labeled_triples(np.array(rows_unique, dtype=str))

# ---------------------------------------------------------------------------- #
# 3. Hyperparameter search
# ---------------------------------------------------------------------------- #

from sklearn.model_selection import ParameterGrid

ALS_GRID = {
    "factors":        [32, 64, 128],
    "regularization": [0.01, 0.1, 1.0],
    "iterations":     [50, 100, 200],
}

BPR_GRID = {
    "factors":    [32, 64, 128],
    "iterations": [100, 200, 500],
    "regularization": [0.01, 0.1],
}

def best_implicit_model(ModelClass, grid, train_matrix, train_indicated,
                        drug_idx, disease_ids, random_seed):
    """
    Grid search using inner validation split from training data only.
    Test fold is never touched.
    """
    rng = np.random.default_rng(random_seed)
    pairs = list(train_indicated)
    rng.shuffle(pairs)
    split = int(len(pairs) * 0.8)
    inner_train = pairs[:split]
    inner_val   = pairs[split:]

    # build inner train matrix
    disease_idx = {d: i for i, d in enumerate(disease_ids)}
    inner_rows = [drug_idx[d] for d, _ in inner_train if d in drug_idx]
    inner_cols = [disease_idx[dis] for _, dis in inner_train if dis in disease_idx]
    inner_data = np.ones(len(inner_rows), dtype=np.float32)
    inner_matrix = sp.csr_matrix(
        (inner_data, (inner_rows, inner_cols)),
        shape=train_matrix.shape
    )

    # inner validation ground truth
    inner_val_relevant: dict[str, set[str]] = {}
    for drug, disease in inner_val:
        inner_val_relevant.setdefault(drug, set()).add(disease)
    inner_eval_drugs = list(inner_val_relevant.keys())[:20]

    best_mrr = -1
    best_params = None

    for params in ParameterGrid(grid):
        model = ModelClass(**params, random_state=random_seed)
        model.fit(inner_matrix, show_progress=False)
        mrr_scores = []
        for drug in inner_eval_drugs:
            if drug not in drug_idx:
                continue
            mrr, _ = implicit_mrr_hits(
                model, drug, inner_val_relevant[drug],
                disease_ids, inner_matrix, drug_idx, disease_idx
            )
            mrr_scores.append(mrr)
        mean_mrr = np.mean(mrr_scores) if mrr_scores else 0
        if mean_mrr > best_mrr:
            best_mrr = mean_mrr
            best_params = params

    print(f"    Best params: {best_params} (inner val MRR: {best_mrr:.3f})")

    # retrain on full training set with best params
    best_model = ModelClass(**best_params, random_state=random_seed)
    best_model.fit(train_matrix, show_progress=False)
    return best_model


def build_model_kwargs(model_name: str, embedding_dim: int) -> dict:
    if model_name == "RGCN":
        return dict(
            embedding_dim=embedding_dim,
            num_layers=3,
            decomposition="bases",
            decomposition_kwargs=dict(num_bases=2),
            edge_dropout=0.5,
            self_loop_dropout=0.5,
        )
    return dict(embedding_dim=embedding_dim)

# ---------------------------------------------------------------------------- #
# 4. Train — 80/20 split
# ---------------------------------------------------------------------------- #

@dataclass
class TrainedRecommender:
    model: object
    full_tf: TriplesFactory
    training_tf: TriplesFactory
    testing_tf: TriplesFactory


def train_recommender(
    tf: TriplesFactory,
    models: list[str] = ["ComplEx", "RotatE"],
    embedding_dim: int = 64,
    num_epochs: int = 200,
    random_seed: int = 42,
) -> dict[str, TrainedRecommender]:
    """
    Falls back to training on the full graph if the split is not feasible
    (too few triples to guarantee entity/relation coverage in both splits).
    """
    recommenders = {}
    for model_name in models:
        result = pipeline(
            training=tf,
            testing=tf,
            model=model_name,
            model_kwargs=build_model_kwargs(model_name, embedding_dim),
            optimizer="Adam",
            optimizer_kwargs=dict(lr=1e-3),
            training_kwargs=dict(num_epochs=num_epochs, use_tqdm=False, batch_size=1024),
            evaluation_kwargs=dict(use_tqdm=False),
            random_seed=random_seed,
        )
        recommenders[model_name] = TrainedRecommender(
            model=result.model,
            full_tf=tf,
            training_tf=tf,
            testing_tf=tf,
        )
        print(f"[{model_name}] training done")
    return recommenders


# ---------------------------------------------------------------------------- #
# 5. Evaluate per relation
# ---------------------------------------------------------------------------- #

def implicit_mrr_hits(model, drug: str, relevant: set[str],
                      disease_ids: list[str], train_matrix, drug_idx, disease_idx,
                      k: int = 10) -> tuple[float, float]:
    """Compute MRR and Hits@k for ALS/BPR by ranking all diseases."""
    uidx = drug_idx[drug]
    # score all diseases
    scores = model.user_factors[uidx] @ model.item_factors.T
    # rank diseases by score descending
    ranked = sorted(
        [(disease_ids[i], float(scores[i])) for i in range(len(disease_ids))],
        key=lambda x: x[1], reverse=True
    )
    # find rank of first relevant disease
    mrr = 0.0
    hits = 0.0
    for rank, (disease, _) in enumerate(ranked, start=1):
        if disease in relevant:
            mrr = 1.0 / rank
            hits = 1.0 if rank <= k else 0.0
            break
    return mrr, hits


def precision_recall_ndcg_at_k(predicted: list[str], relevant: set[str], k: int) -> tuple[float, float, float]:
    pred_k = predicted[:k]
    hits = [1.0 if item in relevant else 0.0 for item in pred_k]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant) if relevant else 0.0
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    ideal = [1.0] * min(len(relevant), k)
    idcg = sum(h / np.log2(i + 2) for i, h in enumerate(ideal))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return precision, recall, ndcg


def evaluate_per_relation(
    rec: TrainedRecommender,
    disease_ids: list[str] | None = None,
    relations_to_evaluate: list[str] | None = None,
) -> pd.DataFrame:
    
    if relations_to_evaluate is None:
        relations_to_evaluate = [INDICATED, CONTRAINDICATED]  # backward-compatible default

    evaluator = RankBasedEvaluator(filtered=True)
    rows = []
    for relation in relations_to_evaluate:
        if relation not in rec.full_tf.relation_to_id:
            continue
        rel_id = rec.full_tf.relation_to_id[relation]
        mask = rec.testing_tf.mapped_triples[:, 1] == rel_id
        relation_triples = rec.testing_tf.mapped_triples[mask]
        if relation_triples.shape[0] == 0:
            continue

        # --- rank-based metrics ---
        disease_entity_ids = (
            torch.tensor([rec.full_tf.entity_to_id[d] for d in disease_ids 
                  if d in rec.full_tf.entity_to_id])
            if disease_ids is not None else None
        )
                
        result = evaluator.evaluate(
            model=rec.model,
            mapped_triples=relation_triples,
            restrict_relations_to=[rel_id],
            restrict_entities_to=disease_entity_ids,
            additional_filter_triples=[rec.training_tf.mapped_triples],
            targets=("tail",), 
            do_time_consuming_checks=False,
            use_tqdm=False,
        )
        row = {
            "relation": relation,
            "n_test":   int(relation_triples.shape[0]),
            "MRR":      result.get_metric("both.realistic.inverse_harmonic_mean_rank"),
            "Hits@5":   result.get_metric("both.realistic.hits_at_5"),
            "Hits@10":  result.get_metric("both.realistic.hits_at_10"),
            "AMRI":     result.get_metric("both.realistic.adjusted_arithmetic_mean_rank_index"),
            "Z-MRR":    result.get_metric("both.realistic.z_inverse_harmonic_mean_rank"),
        }

        # --- Precision@k / Recall@k / NDCG@k ---
        if disease_ids is not None:
            test_relevant: dict[str, set[str]] = {}
            labeled = rec.full_tf.label_triples(relation_triples)
            for drug, _, disease in labeled:
                test_relevant.setdefault(drug, set()).add(disease)

            # compute scores ONCE per drug
            drug_predictions: dict[str, list[str]] = {}
            for drug in test_relevant:
                drug = _normalise_id(drug, rec.full_tf.entity_to_id)  # labels come from the graph already
    
                if drug not in rec.full_tf.entity_to_id:
                    logging.warning(f"Drug '{drug}' not in graph, skipping.")
                    continue
                pred = predict_target(
                    model=rec.model,
                    head=drug,
                    relation=relation,
                    triples_factory=rec.full_tf,
                )
                df = pred.filter_triples(rec.training_tf).df
                df = df[df["tail_label"].isin(disease_ids)]
                df = df.sort_values("score", ascending=False)
                drug_predictions[drug] = df["tail_label"].tolist()

            # reuse predictions for each k
            for k in K_VALUES:
                p_scores, r_scores, n_scores = [], [], []
                for drug, relevant in test_relevant.items():
                    predicted = drug_predictions[drug][:k]  # slice, no recompute
                    p, r, n = precision_recall_ndcg_at_k(predicted, relevant, k)
                    p_scores.append(p)
                    r_scores.append(r)
                    n_scores.append(n)
                row[f"P@{k}"]    = round(np.mean(p_scores), 3)
                row[f"R@{k}"]    = round(np.mean(r_scores), 3)
                row[f"NDCG@{k}"] = round(np.mean(n_scores), 3)

        rows.append(row)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------- #
# 5b. Evaluate per relation, stratified by disease degree (sparse vs dense)
# ---------------------------------------------------------------------------- #

def evaluate_by_disease_degree(
    rec: TrainedRecommender,
    disease_ids: list[str],
    degree_threshold: int | None = None,
    signal_relations: list[str] | None = None,
    relations_to_evaluate: list[str] | None = None,
) -> pd.DataFrame:
    """
    Per-relation MRR/Hits@10, split into "sparse" vs "dense" diseases, to
    check whether an auxiliary relation (e.g. disease similarity) helps
    low-degree diseases and hurts high-degree ones -- a dilution effect --
    rather than being uniformly harmful across the board.

    disease_ids: same list already threaded through evaluate_per_relation
    elsewhere in this file. Required explicitly here (rather than inferring
    "disease" from tail position) since the graded schema's rank_relations
    can differ in shape from the binary schema's.

    signal_relations: which relations count toward degree. Defaults to
    [INDICATED, CONTRAINDICATED] -- auxiliary similarity edges never count
    toward "dense" here, regardless of which experiment (relations= subset)
    produced rec.full_tf. Pass rank_relations + [CONTRAINDICATED] explicitly
    if calling this for the graded schema.

    NOTE on cross-experiment comparability: rec.full_tf is cross_validate()'s
    per-experiment `filtered` graph (see filter_min_degree there), and that
    filtering counts degree from EVERY relation present in the experiment's
    ablated graph, not just signal_relations -- so a disease can survive
    filtering in "Full model" partly on the strength of its disease-similarity
    edges, and be dropped once those edges are removed in "No disease
    similarity". The sparse/dense buckets computed here are internally
    consistent within one experiment, but the exact disease set being
    stratified isn't guaranteed identical between the two experiments you're
    comparing -- worth spot-checking n_test / disease counts printed below
    before reading too much into small differences.

    degree_threshold: diseases with degree < threshold are "sparse", >=
    threshold are "dense". Defaults to the median degree across disease_ids
    actually present in this fold's graph.
    """
    if signal_relations is None:
        signal_relations = [INDICATED, CONTRAINDICATED]
    if relations_to_evaluate is None:
        relations_to_evaluate = signal_relations

    tf = rec.full_tf
    signal_ids = torch.tensor([
        tf.relation_to_id[r] for r in signal_relations if r in tf.relation_to_id
    ])
    if signal_ids.numel() == 0:
        print("  WARNING: none of signal_relations are in this fold's graph -- skipping degree stratification.")
        return pd.DataFrame(columns=["relation", "disease_degree", "n_test", "MRR", "Hits@10"])

    triples = tf.mapped_triples
    signal_mask = torch.isin(triples[:, 1], signal_ids)
    signal_triples = triples[signal_mask]
    heads, tails = signal_triples[:, 0], signal_triples[:, 2]
    degree_all = torch.bincount(torch.cat([heads, tails]), minlength=tf.num_entities)

    disease_entity_ids = torch.tensor([
        tf.entity_to_id[d] for d in disease_ids if d in tf.entity_to_id
    ], dtype=torch.long)
    if disease_entity_ids.numel() == 0:
        print("  WARNING: none of the given disease_ids are present in this fold's graph -- skipping degree stratification.")
        return pd.DataFrame(columns=["relation", "disease_degree", "n_test", "MRR", "Hits@10"])

    disease_degrees = degree_all[disease_entity_ids]
    if degree_threshold is None:
        degree_threshold = int(disease_degrees.median().item())

    sparse_ids = disease_entity_ids[disease_degrees < degree_threshold]
    dense_ids = disease_entity_ids[disease_degrees >= degree_threshold]
    print(f"  disease degree split (threshold={degree_threshold}): "
          f"{sparse_ids.numel()} sparse, {dense_ids.numel()} dense "
          f"(of {disease_entity_ids.numel()} diseases scoreable in this fold)")

    evaluator = RankBasedEvaluator(filtered=True)
    rows = []
    for relation in relations_to_evaluate:
        if relation not in tf.relation_to_id:
            continue
        rel_id = tf.relation_to_id[relation]
        rel_mask = rec.testing_tf.mapped_triples[:, 1] == rel_id
        for label, id_set in (("sparse", sparse_ids), ("dense", dense_ids)):
            if id_set.numel() == 0:
                continue
            bucket_mask = torch.isin(rec.testing_tf.mapped_triples[:, 2], id_set)
            subset = rec.testing_tf.mapped_triples[rel_mask & bucket_mask]
            if subset.shape[0] == 0:
                continue
            result = evaluator.evaluate(
                model=rec.model,
                mapped_triples=subset,
                restrict_relations_to=[rel_id],
                restrict_entities_to=disease_entity_ids,
                additional_filter_triples=[rec.training_tf.mapped_triples],
                targets=("tail",),
                do_time_consuming_checks=False,
                use_tqdm=False,
            )
            rows.append({
                "relation": relation,
                "disease_degree": label,
                "n_test": int(subset.shape[0]),
                "MRR": result.get_metric("both.realistic.inverse_harmonic_mean_rank"),
                "Hits@10": result.get_metric("both.realistic.hits_at_10"),
            })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------- #
# 6. Leave-one-out
# ---------------------------------------------------------------------------- #

def leave_one_out_evaluate(
    tf: TriplesFactory,
    models: list[str] | str = "ComplEx",
    embedding_dim: int = 64,
    num_epochs: int = 200,
    random_seed: int = 42,
    disease_ids: list[str] | None = None,
    k_values: tuple = (5, 10),
    use_veto: bool = True,
    experiments_name: str = "Full model",  
    rank_relations: list[str] | None = None,
) -> pd.DataFrame:
    """
    Leave-one-out evaluation:
    For each drug, hold out one positive (rank-relation) triple, train on
    the rest, evaluate ranking of the held-out disease.
    Every drug always appears in training -- no cold start.

    rank_relations: which relations count as "positive" evidence to hold
    out. Defaults to [INDICATED] for the binary schema; pass
    [DISEASE_MODIFYING, SYMPTOMATIC] for the graded PharmacotherapyDB schema.
    Held-out triples are pooled across all rank_relations, but each triple's
    own relation is tracked and used for re-prediction after training, so a
    held-out SYMPTOMATIC triple is never scored against an is_indicated (or
    otherwise wrong) prediction.
    """

    if isinstance(models, str):
        models = [models]

    if rank_relations is None:
        rank_relations = [INDICATED]  # backward-compatible default

    rank_rel_ids = torch.tensor([
        tf.relation_to_id[r] for r in rank_relations if r in tf.relation_to_id
    ])
    if rank_rel_ids.numel() == 0:
        raise ValueError(
            f"None of {rank_relations} found in graph relations {list(tf.relation_to_id)}"
        )

    # get all rank-relation triples (pooled across e.g. DM + SYM)
    mask = torch.isin(tf.mapped_triples[:, 1], rank_rel_ids)
    rank_triples = tf.mapped_triples[mask]

    # group by drug
    drug_to_triples: dict[int, list[int]] = {}
    for idx, triple in enumerate(rank_triples):
        drug_id = triple[0].item()
        drug_to_triples.setdefault(drug_id, []).append(idx)

    # only evaluate drugs with at least 2 positives
    # (need at least 1 for training, 1 for testing)
    eval_drug_ids = [
        drug_id for drug_id, indices in drug_to_triples.items()
        if len(indices) >= 2
    ]
    print(f"Drugs eligible for LOO evaluation: {len(eval_drug_ids)}")

    # decide the held-out triple per drug ONCE, shared across every model
    rng = np.random.default_rng(random_seed)
    held_out_by_drug = {
        drug_id: rank_triples[rng.choice(drug_to_triples[drug_id])]
        for drug_id in eval_drug_ids
    }

    contra_available = CONTRAINDICATED in tf.relation_to_id
    if use_veto and not contra_available:
        print(f"WARNING: use_veto=True but '{CONTRAINDICATED}' not in graph -- veto disabled for this run.")

    rows = []
    for model_name in models:
        print(f"  LOO for model: {model_name}")
        for drug_id, held_out_triple in held_out_by_drug.items():
            drug = tf.entity_id_to_label[drug_id]
            held_out_disease = tf.entity_id_to_label[held_out_triple[2].item()]
            held_out_relation = tf.relation_id_to_label[held_out_triple[1].item()]

            keep_mask = ~torch.all(tf.mapped_triples == held_out_triple, dim=1)
            train_tf = tf.clone_and_exchange_triples(mapped_triples=tf.mapped_triples[keep_mask])

            result = pipeline(
                training=train_tf,
                testing=train_tf,
                model=model_name,
                model_kwargs=build_model_kwargs(model_name, embedding_dim),
                optimizer="Adam",
                optimizer_kwargs=dict(lr=1e-3),
                training_kwargs=dict(num_epochs=num_epochs, use_tqdm=False, batch_size=512),
                evaluation_kwargs=dict(use_tqdm=False),
                random_seed=random_seed,
            )

            pred = predict_target(model=result.model, head=drug, relation=held_out_relation,
                                   triples_factory=train_tf)
            df = pred.filter_triples(train_tf).df
            if disease_ids is not None:
                df = df[df["tail_label"].isin(disease_ids)]
            df = df.sort_values("score", ascending=False).reset_index(drop=True)

            if use_veto and contra_available:
                contra_pred = predict_target(model=result.model, head=drug,
                                              relation=CONTRAINDICATED, triples_factory=train_tf)
                contra_df = contra_pred.df.rename(columns={"score": "contra_score"})
                df = df.merge(contra_df[["tail_label", "contra_score"]], on="tail_label", how="left")
                rel_id_contra = train_tf.relation_to_id[CONTRAINDICATED]
                known_contra = train_tf.mapped_triples[train_tf.mapped_triples[:, 1] == rel_id_contra]
                if known_contra.shape[0] > 0:
                    scores = result.model.score_hrt(known_contra).detach().numpy().ravel()
                    veto_thresh = float(np.percentile(scores, 10.0))
                    df = df[df["contra_score"] < veto_thresh]

            rank_series = df[df["tail_label"] == held_out_disease].index
            if len(rank_series) == 0:
                continue
            rank = rank_series[0] + 1

            row = {
                "drug": drug,
                "held_out_disease": held_out_disease,
                "held_out_relation": held_out_relation,
                "rank": rank,
                "model": model_name,
                "experiment": experiments_name,
            }
            for k in k_values:
                row[f"Hits@{k}"] = 1.0 if rank <= k else 0.0
            row["MRR"] = 1.0 / rank
            rows.append(row)

    results_df = pd.DataFrame(rows)

    print("\nLOO Summary (by model):")
    if not results_df.empty:
        summary = results_df.groupby("model").agg(
            n_drugs=("MRR", "size"),
            MRR_mean=("MRR", "mean"),
            MRR_std=("MRR", "std"),
            **{f"Hits@{k}_mean": (f"Hits@{k}", "mean") for k in k_values},
        ).round(3)
        print(summary)

    return results_df


# ---------------------------------------------------------------------------- #
# 7. k-fold cross-validation
# ---------------------------------------------------------------------------- #

def filter_min_degree(tf: TriplesFactory, min_degree: int = 2) -> TriplesFactory:
    """
    Iteratively drop entities with fewer than min_degree total interactions.
    Default is 2 (lower than KGE_RS's 10) because the medjsonify dataset
    is smaller — adjust as needed.
    """
    triples = tf.mapped_triples.clone()
    while True:
        heads, tails = triples[:, 0], triples[:, 2]
        degree = torch.bincount(torch.cat([heads, tails]), minlength=tf.num_entities)
        below  = degree < min_degree
        keep   = ~(below[heads] | below[tails])
        if keep.all():
            break
        triples = triples[keep]
        if triples.shape[0] == 0:
            raise ValueError("min_degree filtering removed all triples — threshold too high.")
    return TriplesFactory.from_labeled_triples(tf.label_triples(triples))


def coverage_safe_folds(
    tf: TriplesFactory, k: int = 5, random_state: int = 0
) -> list[tuple[TriplesFactory, TriplesFactory]]:
    """
    Build k disjoint (training, testing) fold pairs.
    A minimal coverage set is pinned into every fold's training set so that
    every entity and relation appears at least once in training.
    """

    triples   = tf.mapped_triples
    seed_mask = _get_cover_deterministic(triples)
    seed      = triples[seed_mask]
    remaining = triples[~seed_mask]

    generator = torch.Generator().manual_seed(random_state)
    perm      = torch.randperm(remaining.shape[0], generator=generator)
    remaining = remaining[perm]
    fold_id   = torch.arange(remaining.shape[0]) % k
    folds     = [remaining[fold_id == i] for i in range(k)]

    splits = []
    for i in range(k):
        test_triples  = folds[i]
        train_triples = torch.cat([seed] + [folds[j] for j in range(k) if j != i], dim=0)
        train_tf = tf.clone_and_exchange_triples(mapped_triples=train_triples)
        test_tf  = tf.clone_and_exchange_triples(
            mapped_triples=test_triples, create_inverse_triples=False
        )
        splits.append((train_tf, test_tf))
    return splits

def _export_folds(folds, tf, k, random_seed):
    """v3.1 (Dec 2026): write each fold as head,relation,tail CSV files with the original
    identifiers, only when PHARMALINK_SPLITS_DIR is set. Changes no result."""
    base = os.environ.get("PHARMALINK_SPLITS_DIR")
    if not base:
        return
    out = Path(base) / f"seed_{random_seed}" / f"k{k}"
    out.mkdir(parents=True, exist_ok=True)
    ent, rel = tf.entity_id_to_label, tf.relation_id_to_label
    for i, (train_tf, test_tf) in enumerate(folds):
        for name, part in (("train", train_tf), ("test", test_tf)):
            path = out / f"fold_{i}_{name}.csv"
            if path.exists():            # folds are shared by all models of a run: write once
                continue
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = _csv.writer(f, lineterminator="\n")
                w.writerow(["head", "relation", "tail"])
                w.writerows((ent[h], rel[r], ent[t]) for h, r, t in part.mapped_triples.tolist())
    print(f"Folds written to {out}")
    
def cross_validate(
    tf: TriplesFactory,
    relations: list[str] | None = None,
    rank_relations: list[str] | None = None,   # which relations count as "positive" for ALS/BPR & ranking eval
    use_veto: bool = True,
    k: int = 5,
    min_degree: int = 2,
    models: list[str] = ["ComplEx", "RotatE"],
    embedding_dim: int = 64,
    num_epochs: int = 200,
    random_seed: int = 0,
    disease_ids: list[str] | None = None,
    output_dir: Path | None = None,  
    benchmark: bool = False,
    experiments_name: str = "default",
    include_als: bool = True,
    degree_stratify: bool = False,
    degree_threshold: int | None = None,
    eval_relations: list[str] | None = None,
    fold_relations: list[str] | None = None,
    veto_eval: bool = False,
    veto_percentiles: list[float] | None = None,
    veto_random_reps: int = 100,
) -> pd.DataFrame:
    """
    Train and evaluate across k coverage-safe folds.

    fold_relations (W2, Oct 2026): relations used to build the filtered graph
    and the folds. When given (run() passes the Full-model relations), every
    ablation configuration shares the SAME entities, folds and test triples;
    the configuration only removes its ablated relations from the TRAINING
    triples. When None (legacy protocol, --legacy-ablation-folds), the graph is
    filtered and split per configuration, so configurations are tested on
    different pairs; this confounded the published ablation (Table 6).
    Returns per-relation MRR / Hits@{5,10} as mean ± std across folds.

    degree_stratify: if True, also evaluates each fold's already-trained
    model split by disease degree (sparse/dense -- see
    evaluate_by_disease_degree docstring) and writes the results to
    output_dir as a side CSV (cv_degree_results_incremental_...). Adds no
    extra training -- reuses the same `rec` already trained for the normal
    per-relation evaluation below. Requires output_dir to actually be
    written anywhere; if output_dir is None, results are computed and
    printed but not saved.
    """

    if relations is None:
        relations = [INDICATED, CONTRAINDICATED, DRUG_SIMILAR_TO, DISEASE_SIMILAR_TO]
    if rank_relations is None:
        rank_relations = [INDICATED]  # backward-compatible default for binary schema

    rank_set = set(rank_relations)
    if eval_relations is None:
        eval_relations = rank_relations + [CONTRAINDICATED]  # backward-compatible default

    # Step 1 — filter to the fold-defining relations (shared across configurations
    # unless the legacy per-configuration protocol is requested)
    base_relations = fold_relations if fold_relations is not None else relations
    mask = torch.isin(
        tf.mapped_triples[:, 1],
        torch.tensor([tf.relation_to_id[r] for r in base_relations if r in tf.relation_to_id])
    )
    tf_ablated = TriplesFactory.from_labeled_triples(
        tf.label_triples(tf.mapped_triples[mask])
    )

    # Step 2 — filter min degree on the ABLATED graph, not the original
    filtered = filter_min_degree(tf_ablated, min_degree=min_degree)
    print(f"After min_degree={min_degree} filtering: {filtered.num_entities} entities, "
          f"{filtered.num_triples} triples (from {tf_ablated.num_entities} / {tf_ablated.num_triples}).")

    triples    = filtered.mapped_triples
    seed_mask  = _get_cover_deterministic(triples)
    n_seed     = seed_mask.sum().item()
    n_total    = triples.shape[0]
    print(f"Seed: {n_seed} / {n_total} triples ({100*n_seed/n_total:.1f}%)")
    
    # exit()
    # Step 3 — everything else unchanged, uses filtered which is now experiment-aware
    folds = coverage_safe_folds(filtered, k=k, random_state=random_seed)
    _export_folds(folds, filtered, k, random_seed)       # v3.1: write the folds (opt-in)
    per_fold = []
    per_fold_degree = []

    # Relations this configuration may train and evaluate on.
    config_rel_ids = torch.tensor(
        [filtered.relation_to_id[r] for r in relations if r in filtered.relation_to_id])
    if fold_relations is not None:
        print(f"Fixed-fold protocol: training on {sorted(r for r in relations if r in filtered.relation_to_id)}; "
              f"test pairs identical across configurations.")

    for fold_idx, (training_tf, testing_tf) in enumerate(folds):
        if fold_relations is not None:
            # same split for every configuration; drop ablated relations from
            # training, and evaluate only relations this configuration trains on
            training_tf = training_tf.clone_and_exchange_triples(
                mapped_triples=training_tf.mapped_triples[
                    torch.isin(training_tf.mapped_triples[:, 1], config_rel_ids)])
            testing_tf = testing_tf.clone_and_exchange_triples(
                mapped_triples=testing_tf.mapped_triples[
                    torch.isin(testing_tf.mapped_triples[:, 1], config_rel_ids)],
                create_inverse_triples=False)

        # --- shared train/test indicated pairs for ALS and BPR ---
        # NOTE: ALS/BPR only model one binary interaction matrix, so for the
        # graded schema this pools DISEASE_MODIFYING + SYMPTOMATIC into a
        # single "positive" signal -- ALS/BPR cannot represent the DM/SYM
        # distinction the way the KGE models' lexicographic ranking can.
        train_indicated = [(h, t) for h, r, t in
                           filtered.label_triples(training_tf.mapped_triples)
                           if r in rank_set]
        test_indicated  = [(h, t) for h, r, t in
                           filtered.label_triples(testing_tf.mapped_triples)
                           if r in rank_set]

        drug_ids_fold    = sorted(filtered.entity_to_id)
        disease_ids_fold = disease_ids or sorted(filtered.entity_to_id)
        drug_idx    = {d: i for i, d in enumerate(drug_ids_fold)}
        disease_idx = {d: i for i, d in enumerate(disease_ids_fold)}

        # build sparse matrix for this fold only
        rows = [drug_idx[d] for d, _ in train_indicated if d in drug_idx]
        cols = [disease_idx[dis] for _, dis in train_indicated if dis in disease_idx]
        data = np.ones(len(rows), dtype=np.float32)
        train_matrix = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(len(drug_ids_fold), len(disease_ids_fold))
        )

        # ground truth for this fold
        test_relevant: dict[str, set[str]] = {}
        for drug, disease in test_indicated:
            # labels come straight from the graph, so they already match
            # disease_ids_fold; rewriting DOID: to DOID_ here broke matching.
            test_relevant.setdefault(drug, set()).add(disease)
        eval_drugs = sorted(test_relevant)

        # --- KGE models ---
        for model_name in models:
            result = pipeline(
                    training=training_tf,
                    testing=testing_tf,
                    model=model_name,
                    model_kwargs=build_model_kwargs(model_name, embedding_dim),
                    optimizer="Adam",
                    optimizer_kwargs=dict(lr=1e-3),
                    training_kwargs=dict(num_epochs=num_epochs, use_tqdm=False, batch_size=1024,),
                    evaluation_kwargs=dict(use_tqdm=False, ),                     
                    random_seed=random_seed * 100 + fold_idx,
                )
            rec = TrainedRecommender(
                model=result.model,
                full_tf=filtered,
                training_tf=training_tf,
                testing_tf=testing_tf,
            )
            fold_metrics = evaluate_per_relation(
                rec, 
                disease_ids=disease_ids_fold,
                relations_to_evaluate=eval_relations,
                )
            fold_metrics["fold"]  = fold_idx
            fold_metrics["model"] = model_name
            fold_metrics["k"] = k 
            fold_metrics["embedding_dim"] = embedding_dim
            fold_metrics["num_epochs"] = num_epochs
            fold_metrics["experiment"] = experiments_name   # add this line -- use your actual loop variable name
            per_fold.append(fold_metrics)
            print(f"    {model_name} done")

            # --- optional: held-out veto evaluation 
            if veto_eval and experiments_name == "Full model":
                from veto_eval import evaluate_veto_fold, make_pykeen_scorer, append_rows
                veto_rows = evaluate_veto_fold(
                    filtered.label_triples(training_tf.mapped_triples),
                    filtered.label_triples(testing_tf.mapped_triples),
                    make_pykeen_scorer(result.model, filtered.relation_to_id),
                    filtered.entity_to_id,
                    percentiles=veto_percentiles or [5, 10, 25, 50],
                    top_k=10,
                    n_random=veto_random_reps,
                    seed=random_seed * 1000 + fold_idx,
                    meta={"model": model_name, "seed": random_seed, "fold": fold_idx,
                            "experiment": experiments_name},
                )
                if output_dir is not None:
                    append_rows(veto_rows, output_dir /
                                f"veto_eval_k{k}_dim{embedding_dim}_ep{num_epochs}.csv")
                print(f"    {model_name} veto eval: {len(veto_rows)} rows")
            
            # save after each fold/model
            if output_dir is not None:
                _save_incremental(per_fold, output_dir / f"cv_results_incremental_k{k}_dim{embedding_dim}_ep{num_epochs}.csv")

            # --- optional: same trained `rec`, split by disease degree instead
            # of pooled -- no extra training, just an extra evaluator.evaluate() call ---
            if degree_stratify:
                degree_metrics = evaluate_by_disease_degree(
                    rec,
                    disease_ids=disease_ids_fold,
                    degree_threshold=degree_threshold,
                    signal_relations=eval_relations,
                    relations_to_evaluate=eval_relations,
                )
                if not degree_metrics.empty:
                    degree_metrics["fold"] = fold_idx
                    degree_metrics["model"] = model_name
                    degree_metrics["k"] = k
                    degree_metrics["embedding_dim"] = embedding_dim
                    degree_metrics["num_epochs"] = num_epochs
                    degree_metrics["experiment"] = experiments_name
                    per_fold_degree.append(degree_metrics)
                    if output_dir is not None:
                        _save_degree_incremental(
                            per_fold_degree,
                            output_dir / f"cv_degree_results_incremental_k{k}_dim{embedding_dim}_ep{num_epochs}.csv",
                        )

            
        if True: ## ALS/BPR baselines on every dataset (BiB plan); was: if not benchmark 
        
            implicit_runs = []

            if include_als:
                # --- ALS ---
                print("    Grid searching ALS...")
                als = best_implicit_model(AlternatingLeastSquares, ALS_GRID,
                                        train_matrix, train_indicated,
                                        drug_idx, disease_ids_fold, random_seed)
                implicit_runs.append(("ALS", als))

            # --- BPR ---
            print("    Grid searching BPR...")
            bpr = best_implicit_model(BayesianPersonalizedRanking, BPR_GRID,
                                    train_matrix, train_indicated,
                                    drug_idx, disease_ids_fold, random_seed)
            implicit_runs.append(("BPR", bpr))

            for model_name, implicit_model in implicit_runs:
                mrr_scores, hits10_scores, hits5_scores = [], [], []
                for drug in eval_drugs:
                    if drug not in drug_idx:
                        continue
                    mrr, hits10 = implicit_mrr_hits(
                        implicit_model, drug, test_relevant[drug],
                        disease_ids_fold, train_matrix, drug_idx, disease_idx, k=10
                    )
                    _, hits5 = implicit_mrr_hits(
                        implicit_model, drug, test_relevant[drug],
                        disease_ids_fold, train_matrix, drug_idx, disease_idx, k=5
                    )
                    mrr_scores.append(mrr)
                    hits10_scores.append(hits10)
                    hits5_scores.append(hits5)

                row = {
                    "relation": "+".join(sorted(rank_relations)),  # e.g. "is_indicated" or "is_disease_modifying+is_symptomatic"
                    "fold": fold_idx,
                    "model": model_name,
                    "experiment": experiments_name,
                    "k": k,
                    "embedding_dim": embedding_dim,
                    "num_epochs": num_epochs,
                    "MRR":     round(np.mean(mrr_scores), 3),
                    "Hits@5":  round(np.mean(hits5_scores), 3),
                    "Hits@10": round(np.mean(hits10_scores), 3),
                    "AMRI":    float("nan"),
                    "Z-MRR":   float("nan"),
                }
                
                for k_val in K_VALUES:
                    p_scores, r_scores, n_scores = [], [], []
                    for drug in eval_drugs:
                        if drug not in drug_idx:
                            continue
                        uidx = drug_idx[drug]
                        ids, _ = implicit_model.recommend(
                            uidx, train_matrix[uidx],
                            N = k_val, filter_already_liked_items=True
                        )
                        predicted = [disease_ids_fold[i] for i in ids]
                        p, r, n = precision_recall_ndcg_at_k(predicted, test_relevant[drug], k_val)
                        p_scores.append(p)
                        r_scores.append(r)
                        n_scores.append(n)
                    # convert dict to DataFrame before appending
                    row[f"P@{k_val}"]    = round(np.mean(p_scores), 3)
                    row[f"R@{k_val}"]    = round(np.mean(r_scores), 3)
                    row[f"NDCG@{k_val}"] = round(np.mean(n_scores), 3)
                
                per_fold.append(pd.DataFrame([row]))
                # save after each ALS/BPR fold
                if output_dir is not None:
                    _save_incremental(per_fold, output_dir / f"cv_results_incremental_k{k}_dim{embedding_dim}_ep{num_epochs}.csv")

            print(f"    ALS/BPR done")
            print(f"  fold {fold_idx} done")

    all_folds = pd.concat(per_fold, ignore_index=True)
    summary = (
        all_folds.groupby(["experiment", "model", "relation"])[
            ["MRR", "Hits@5", "Hits@10", "P@5", "R@5", "NDCG@5", "P@10", "R@10", "NDCG@10"]
        ]
        .agg(["mean", "std"])
        .round(3)
    )
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reset_index()
    return summary


def _save_incremental(per_fold: list, path: Path) -> None:
    """Save current fold results to CSV, overwriting with the full in-memory state."""
    try:
        df = pd.concat(per_fold, ignore_index=True)

        if path.exists():
            existing = pd.read_csv(path)
            # drop any rows from this exact run (experiment+model+k+dim+epochs+fold+relation)
            # to avoid duplicates if this script is ever re-run/resumed
            key_cols = ["experiment", "model", "k", "embedding_dim", "num_epochs", "fold", "relation"]
            merged = pd.concat([existing, df], ignore_index=True)
            merged = merged.drop_duplicates(subset=key_cols, keep="last")
        else:
            merged = df

        # canonical column order: identifying columns first, metrics after
        id_cols = ["experiment", "model", "k", "embedding_dim", "num_epochs", "fold", "relation"]
        id_cols = [c for c in id_cols if c in merged.columns]
        other_cols = [c for c in merged.columns if c not in id_cols]
        merged = merged[id_cols + other_cols]

        merged.to_csv(path, index=False)
    except Exception as e:
        print(f"  Warning: failed to save incremental results: {e}")


def _save_degree_incremental(per_fold_degree: list, path: Path) -> None:
    """
    Same pattern as _save_incremental, but the dedup key includes
    disease_degree -- otherwise the sparse and dense rows for the same
    (experiment, model, k, dim, epochs, fold, relation) would collide and
    drop_duplicates(keep="last") would silently discard one of them.
    """
    try:
        df = pd.concat(per_fold_degree, ignore_index=True)

        if path.exists():
            existing = pd.read_csv(path)
            key_cols = ["experiment", "model", "k", "embedding_dim", "num_epochs",
                        "fold", "relation", "disease_degree"]
            merged = pd.concat([existing, df], ignore_index=True)
            merged = merged.drop_duplicates(subset=key_cols, keep="last")
        else:
            merged = df

        id_cols = ["experiment", "model", "k", "embedding_dim", "num_epochs",
                   "fold", "relation", "disease_degree"]
        id_cols = [c for c in id_cols if c in merged.columns]
        other_cols = [c for c in merged.columns if c not in id_cols]
        merged = merged[id_cols + other_cols]

        merged.to_csv(path, index=False)
    except Exception as e:
        print(f"  Warning: failed to save incremental degree results: {e}")


# ---------------------------------------------------------------------------- #
# 8. Contraindication veto threshold
# ---------------------------------------------------------------------------- #

def contraindication_threshold(
    rec: TrainedRecommender, percentile: float = 10.0
) -> float:
    """
    Score every known true contraindication in the training set and take
    the given percentile as the veto threshold.
    """
    rel_id       = rec.full_tf.relation_to_id[CONTRAINDICATED]
    mask         = rec.training_tf.mapped_triples[:, 1] == rel_id
    known_contra = rec.training_tf.mapped_triples[mask]
    if known_contra.shape[0] == 0:
        raise ValueError("No contraindicated triples in training split.")
    scores = rec.model.score_hrt(known_contra).detach().numpy().ravel()
    return float(np.percentile(scores, percentile))


# ---------------------------------------------------------------------------- #
# 9. Recommend
# ---------------------------------------------------------------------------- #

def recommend_for_drug(
    rec: TrainedRecommender,
    drug: str,
    candidate_diseases: Sequence[str] | None = None,
    veto_threshold: float | None = None,
    only_novel: bool = True,
    top_k: int = 10,
    rank_relations: list[str] | None = None,
) -> pd.DataFrame:
    """
    Rank diseases for a given drug by ranking-relation score(s), vetoing any
    candidate whose contraindication score crosses the threshold.

    rank_relations: which relations to rank by, in priority order. Defaults
    to [INDICATED] for the binary schema. Pass [DISEASE_MODIFYING, SYMPTOMATIC]
    for the graded PharmacotherapyDB schema -- candidates are sorted
    lexicographically (disease-modifying evidence outranks symptomatic
    evidence) rather than blended into one score.
    """
    if rank_relations is None:
        rank_relations = [INDICATED]  # backward-compatible default

    has_contra = CONTRAINDICATED in rec.full_tf.relation_to_id
    if veto_threshold is None and has_contra:
        veto_threshold = contraindication_threshold(rec)

    drug = _normalise_id(drug, rec.full_tf.entity_to_id)
    if drug not in rec.full_tf.entity_to_id:
        raise ValueError(f"Drug '{drug}' not found in graph. "
                          f"Known drugs (sample): {list(rec.full_tf.entity_to_id)[:5]}")

    # one score column per rank relation -- never blended into a single number
    score_cols = []
    merged = None
    for relation in rank_relations:
        pred = predict_target(
            model=rec.model, head=drug, relation=relation, triples_factory=rec.full_tf
        )
        df = pred.filter_triples(rec.full_tf).df if only_novel else pred.df
        score_col = f"{relation}_score"
        df = df.rename(columns={"score": score_col})[["tail_label", score_col]]
        score_cols.append(score_col)
        merged = df if merged is None else merged.merge(df, on="tail_label", how="outer")

    if has_contra:
        contra_pred = predict_target(
            model=rec.model, head=drug, relation=CONTRAINDICATED, triples_factory=rec.full_tf
        )
        contra_df = contra_pred.filter_triples(rec.full_tf).df if only_novel else contra_pred.df
        contra_df = contra_df.rename(columns={"score": "contraindicated_score"})

        merged = merged.merge(
            contra_df[["tail_label", "contraindicated_score"]], on="tail_label", how="left"
        )
        merged["contraindicated_score"] = merged["contraindicated_score"].fillna(-np.inf)
    else:
        # no native contraindication relation (Hetionet, PharmacotherapyDB): no veto
        merged["contraindicated_score"] = np.nan

    if candidate_diseases is not None:
        merged = merged[merged["tail_label"].isin(set(candidate_diseases))].copy()

    if has_contra:
        merged["vetoed"] = merged["contraindicated_score"] >= veto_threshold
    else:
        merged["vetoed"] = False
    merged["recommended"] = ~merged["vetoed"]

    merged = merged.sort_values(score_cols, ascending=False)  # lexicographic across rank_relations
    merged = merged.rename(columns={"tail_label": "disease"})
    merged["drug"] = drug

    return merged[
        ["disease", "drug"] + score_cols + ["contraindicated_score", "vetoed", "recommended"]
    ].head(top_k).reset_index(drop=True)


def _normalise_id(entity_id: str, known=None) -> str:
    """
    Return the form of entity_id that the graph actually uses.
      * If `known` (e.g. tf.entity_to_id) is given and contains the ID as
        written, it is returned unchanged.
      * Otherwise the other separator form is tried (DOID:2449 <-> DOID_2449,
        CHEBI:135901 <-> CHEBI_135901, ...) and returned if the graph has it.
      * Without `known`, the ID is only stripped.
    Before Oct 2026 this always rewrote ':' to '_', which broke matching on
    graphs whose IDs use the colon form.
    """
    entity_id = str(entity_id).strip()
    if known is None or entity_id in known:
        return entity_id
    m = _SEP.match(entity_id)
    if m:
        rest = entity_id[m.end():]
        for sep in (":", "_"):
            alt = f"{m.group(1)}{sep}{rest}"
            if alt in known:
                return alt
    return entity_id

# ---------------------------------------------------------------------------- #
# 8. Standalone entry point — runs both 80/20 and CV
# ---------------------------------------------------------------------------- #
def run_tag(embedding_dim, num_epochs, k=None):
    """k is optional: fold-scoped artifacts include it, full-graph artifacts don't."""
    tag = f"dim{embedding_dim}_ep{num_epochs}"
    if k is not None:
        tag = f"k{k}_{tag}"
    return tag

def build_experiments(
    clinical: list[str],
    rank_relations: list[str],
    has_veto: bool,
    skip_experiments: bool,
    benchmark: bool,
) -> list[tuple[str, list[str], bool]]:
    """
    clinical: the dataset's clinical relations, e.g. [is_indicated,
    is_contraindicated] (PharmaLinkDB, MeDIC), [is_indicated, is_symptomatic]
    (Hetionet), [is_disease_modifying, is_symptomatic] (PharmacotherapyDB).
    Veto experiments exist only when has_veto (native contraindication relation).
    For PharmaLinkDB and MeDIC this returns exactly the same experiments as before.
    """
    aux = [DRUG_SIMILAR_TO, DISEASE_SIMILAR_TO]
    full = list(clinical) + aux
    indication_only = list(rank_relations)

    if benchmark:
        return [("Full model", full, has_veto)] + ([("No veto", full, False)] if has_veto else [])
    if skip_experiments:
        return [("Full model", full, has_veto)]
    experiments = [
        ("Full model",            full,                                         has_veto),
        ("No drug similarity",    [r for r in full if r != DRUG_SIMILAR_TO],    has_veto),
        ("No disease similarity", [r for r in full if r != DISEASE_SIMILAR_TO], has_veto),
    ]
    if has_veto:
        experiments += [
            ("No contraindication", indication_only + aux, False),
            ("No veto",             full,                  False),
        ]
    experiments.append(("Indication only", indication_only, False))
    return experiments

def _resolve_benchmark_file(input_dir: Path, benchmark: str, fname: str) -> str:
    """Find a benchmark file in input_dir/<benchmark>/ or directly in input_dir.
    Stops if it is in neither, or if both copies exist and differ."""
    sub, flat = input_dir / benchmark / fname, input_dir / fname
    found = [p for p in (sub, flat) if p.exists()]
    if not found:
        raise FileNotFoundError(f"{fname}: not found in {input_dir / benchmark} or {input_dir}")
    if len(found) == 2 and sub.read_bytes() != flat.read_bytes():
        raise ValueError(f"{fname}: two different copies ({sub}, {flat}); keep one")
    print(f"  {fname} -> {found[0]}")
    return str(found[0])

def run(
    indicated_csv: str,
    contraindicated_csv: str,
    drug_similar_csv: str,
    disease_similar_csv: str | None = None,
    models: list[str] = ["ComplEx"], 
    skip_experiments: bool = False,
    embedding_dim: int = 64,
    num_epochs: int = 200,
    top_k: int = 10,
    cv_k: int = 5,
    output_dir: Path = Path("results"),
    quick: bool = False,
    loo: bool = False,
    benchmark: str | None = None,    # None | "hetionet" | "medic" | "pharmacotherapydb"
    degree_stratify: bool = False,
    degree_threshold: int | None = None,
    seed: int = 0,
    legacy_ablation_folds: bool = False,
    veto_eval: bool = False,
    veto_percentiles: list[float] | None = None,
    veto_random_reps: int = 100,
) -> TrainedRecommender:
    """
    Full pipeline:
      1. Load CSVs
      2. Build knowledge graph
      3. k-fold cross-validation + experiment study 
      4. Train final model on full graph
    """

    try:
        import pykeen; _pk = pykeen.get_version()
    except Exception:
        _pk = "?"
    print(f"Environment: torch {torch.__version__}, pykeen {_pk}, cuda {torch.cuda.is_available()}, "
        f"deterministic {os.environ.get('PHARMALINK_DETERMINISTIC') == '1'}", flush=True)

    # ensure output directory exists
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if benchmark is not None and benchmark not in BENCHMARK_CONFIGS:
        raise ValueError(f"Unknown benchmark {benchmark!r}; choose from {list(BENCHMARK_CONFIGS)}")

    schema = BENCHMARK_CONFIGS[benchmark]["schema"] if benchmark else "binary"

    if benchmark:
        print(f"Benchmark mode: using {benchmark} CSVs...")
        input_dir = Path(indicated_csv).parent
        cfg = BENCHMARK_CONFIGS[benchmark]["files"]
        paths = {k: _resolve_benchmark_file(input_dir, benchmark, v) for k, v in cfg.items()}
    else:
        paths = dict(
            indicated_csv=indicated_csv,
            contraindicated_csv=contraindicated_csv,
            drug_similar_csv=drug_similar_csv,
            disease_similar_csv=disease_similar_csv,
        )

    if schema == "binary":
        # second clinical relation: is_contraindicated (PharmaLinkDB, MeDIC)
        # or is_symptomatic (Hetionet CpD, which has no safety semantics)
        second = BENCHMARK_CONFIGS[benchmark].get("second_relation", CONTRAINDICATED) if benchmark else CONTRAINDICATED
        indicated_pairs, second_pairs, drug_similar_pairs, disease_similar_pairs = load_pairs_from_csvs(
            paths["indicated_csv"], paths.get("contraindicated_csv") or paths.get("symptomatic_csv"),
            paths["drug_similar_csv"], paths.get("disease_similar_csv"),
        )
        relation_pairs = {
            INDICATED: indicated_pairs,
            second: second_pairs,
            DRUG_SIMILAR_TO: drug_similar_pairs,
            DISEASE_SIMILAR_TO: disease_similar_pairs or [],
        }
        rank_relations = [INDICATED]
        clinical = [INDICATED, second]
    else:  # graded (PharmacotherapyDB): no contraindication relation
        modifying_pairs, symptomatic_pairs, _, drug_similar_pairs, disease_similar_pairs = load_graded_pairs_from_csvs(
            paths["modifying_csv"], paths["symptomatic_csv"], paths.get("contraindicated_csv"),
            paths["drug_similar_csv"], paths.get("disease_similar_csv"),
        )
        relation_pairs = {
            DISEASE_MODIFYING: modifying_pairs,
            SYMPTOMATIC: symptomatic_pairs,
            DRUG_SIMILAR_TO: drug_similar_pairs,
            DISEASE_SIMILAR_TO: disease_similar_pairs or [],
        }
        rank_relations = [DISEASE_MODIFYING, SYMPTOMATIC]
        clinical = [DISEASE_MODIFYING, SYMPTOMATIC]

    relation_pairs = {r: p for r, p in relation_pairs.items() if p or r in AUXILIARY_RELATIONS}
    clinical = [r for r in clinical if relation_pairs.get(r)]
    check_graph(relation_pairs, clinical)
    all_dis_drug_pairs = [p for r in clinical for p in relation_pairs[r]]
    # rank-then-veto needs a native contraindication relation (PharmaLinkDB, MeDIC)
    has_veto = CONTRAINDICATED in clinical
    eval_relations = list(clinical)          # every clinical relation is evaluated
    print(f"Clinical relations: {clinical} | veto: {'on' if has_veto else 'off (no contraindication relation)'}")

    drug_ids = sorted({d for d, _ in all_dis_drug_pairs})
    disease_ids = sorted({dis for _, dis in all_dis_drug_pairs})
    print(f"Unique drugs:    {len(drug_ids)}")
    print(f"Unique diseases: {len(disease_ids)}")

    # 2. Build graph
    # tf = build_triples_factory(indicated_pairs, contraindicated_pairs, drug_similar_pairs, disease_similar_pairs)
    tf = build_triples_factory(relation_pairs)
    print(f"\nGraph — entities: {tf.num_entities}, "
          f"relations: {tf.num_relations}, triples: {tf.num_triples}")

    all_experiments = build_experiments(clinical, rank_relations, has_veto, skip_experiments, bool(benchmark))
    loo_experiments = [e for e in all_experiments if e[0] in ("Full model", "No veto")]

    # -----------------------------------------------------------------------
    # LOO mode (GPU recommended)
    # -----------------------------------------------------------------------
    if loo:
        print("\n[LOO mode] Leave-one-out evaluation...")
        loo_all = []
        for experiments_name, relations, use_veto in loo_experiments:
            print(f"\n--- LOO Experiment: {experiments_name} ---")
            loo_df = leave_one_out_evaluate(
                tf,
                models=models,                    
                embedding_dim=embedding_dim,
                num_epochs=num_epochs,
                disease_ids=disease_ids,
                use_veto=use_veto,
                experiments_name=experiments_name,  
                rank_relations=rank_relations,
            )
            loo_all.append(loo_df)

        loo_results = pd.concat(loo_all, ignore_index=True)
        loo_results.to_csv(output_dir / "loo_results.csv", index=False)
        print(f"LOO results saved to {output_dir / 'loo_results.csv'}")
        return
    
    # -----------------------------------------------------------------------
    # Quick mode
    # -----------------------------------------------------------------------
    if quick:
        print("\n[quick mode] Training single model...")
        quick_model = models[0]
        if len(models) > 1:
            print(f"  (quick mode trains one model only; using '{quick_model}', ignoring {models[1:]})")
        recommenders = train_recommender(tf, models=[quick_model], num_epochs=num_epochs)
        rec = recommenders[quick_model]

        print("\nPer-relation metrics:")
        metrics_df = evaluate_per_relation(
            rec, disease_ids=disease_ids,
            relations_to_evaluate=eval_relations,
        )
        print(metrics_df.to_string(index=False))
        metrics_df.to_csv(output_dir / f'kge_metrics_quick_{quick_model}.csv', index=False)

        rank_rel_ids = [tf.relation_to_id[r] for r in rank_relations if r in tf.relation_to_id]
        mask = torch.isin(tf.mapped_triples[:, 1], torch.tensor(rank_rel_ids))
        first_drug_id = tf.mapped_triples[mask][0, 0].item()
        drug = tf.entity_id_to_label[first_drug_id]

        print(f"\nTop-{top_k} recommendations for {drug}:")
        recs = recommend_for_drug(
            rec, drug=drug, rank_relations=rank_relations,
            candidate_diseases=disease_ids, top_k=top_k,
        )
        print(recs.to_string(index=False))
        recs.to_csv(output_dir / f'kge_recommendations_quick_{quick_model}.csv', index=False)
        return rec

    # -----------------------------------------------------------------------
    # 3. k-fold cross-validation + experiment study
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"{cv_k}-FOLD CROSS-VALIDATION + EXPERIMENTS STUDY")
    print(f"{'='*60}")
   
    all_cv_flat = []
    all_results = []
    full_relations = all_experiments[0][1]          # "Full model" relations define the folds
    for name, relations, use_veto in all_experiments:
        if name == "No veto":
            # The veto is applied after ranking and never inside cross-validation,
            # so this configuration only retrains the full model. Skipped (W2).
            print("Skipping 'No veto' in cross-validation: identical to 'Full model' by construction.")
            continue
        print(f"DEBUG: about to call cross_validate with output_dir={output_dir!r} (type={type(output_dir)})")   
        print(f"\n--- Experiment: {name} ---")
        try:
            cv_summary = cross_validate(
                tf,
                relations=relations,
                rank_relations=rank_relations,   # [INDICATED] or [DISEASE_MODIFYING, SYMPTOMATIC]
                use_veto=use_veto,
                k=cv_k,
                models=models,
                embedding_dim=embedding_dim,
                num_epochs=num_epochs,
                disease_ids=disease_ids,
                output_dir=output_dir,
                benchmark=benchmark,
                experiments_name=name,
                degree_stratify=degree_stratify,
                degree_threshold=degree_threshold,
                eval_relations=eval_relations,
                random_seed=seed,
                fold_relations=None if legacy_ablation_folds else full_relations,
                veto_eval=veto_eval, 
                veto_percentiles=veto_percentiles, 
                veto_random_reps=veto_random_reps
            )
            cv_flat = cv_summary.copy().reset_index()
            all_cv_flat.append(cv_flat)
            all_results.append(cv_summary)
            print(f"Experiment '{name}' completed")
            print(cv_summary)
        except Exception as e:
            print(f"Experiment '{name}' skipped: {e}")


    def _build_result_filename(benchmark, loo, models, k, embedding_dim, num_epochs):
        if benchmark:
            base = "benchmark_results"
        elif loo:
            base = "loo_results"
        else:
            base = "experiment_results"
        model_tag = "-".join(sorted(models))
        return f"{base}_{model_tag}_k{k}_dim{embedding_dim}_ep{num_epochs}.csv"

    result_filename = _build_result_filename(benchmark, loo, models, cv_k, embedding_dim, num_epochs)
    experiment_path = output_dir / result_filename


    if all_cv_flat:
        pd.concat(all_cv_flat, ignore_index=True).to_csv(experiment_path, index=False)
        print(f"\nResults saved to {experiment_path}")

    
    mode = "Benchmark" if benchmark else "LOO" if loo else "Experiment"
    print(f"{'='*60}")
    print(f"{mode.upper()} RESULTS")
    print(f"\n{'='*60}")
    if all_results:
        print(pd.concat(all_results))
        print(f"\nResults saved to {experiment_path}")
    else:
        print("No results — all runs were skipped.")

    # -----------------------------------------------------------------------
    # 4. Final model on full graph for recommendations
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("FINAL MODEL (full graph, for recommendations)")
    print(f"{'='*60}")
   
    # Final model: seed 0 keeps the published seed (42); other runs get their own.
    final_seed = 42 if seed == 0 else 42 + seed
    print(f"Final model training seed: {final_seed}")
    recommenders = train_recommender(
        tf,
        models=models,
        embedding_dim=embedding_dim,
        num_epochs=num_epochs,
        random_seed=final_seed,
    )

    # -----------------------------------------------------------------------
    # 5. Recommendations
    # -----------------------------------------------------------------------
    import json
    # load mapping once (only for Hetionet; for your primary dataset this is a no-op)
    try:
        with open(output_dir / "hetionet_id_to_name.json") as f:
            id_to_name = json.load(f)
    except FileNotFoundError:
        id_to_name = {}  # primary dataset: IDs are already the canonical labels

    for model_name, rec in recommenders.items():
        print(f"\n{'='*60}")
        print(f"RECOMMENDATIONS (top {top_k})")
        print(f"{'='*60}")
        all_recs = []
        skipped = []
        for drug in drug_ids:
            try:
                recs = recommend_for_drug(
                    rec, drug=drug, rank_relations=rank_relations,
                    candidate_diseases=disease_ids, top_k=top_k
                )
                recommended = recs[recs["recommended"]]
                recs["drug"] = drug
                recs["disease"] = recs["disease"].map(lambda x: id_to_name.get(x, x))
                drug_display = id_to_name.get(drug, drug)

                vetoed_count = recs[recs["vetoed"] == True].shape[0]
                print(f"Vetoed recommendations: {vetoed_count}")

                all_recs.append(recs)
                print(f"\n{drug_display}: {len(recommended)} recommended disease(s)")
                if not recommended.empty:
                    print(recommended.to_string(index=False))
            except Exception as e:
                skipped.append((drug, str(e)))
                print(f"  {drug}: skipped ({e})")

        if skipped:
            print(f"\nWARNING: {len(skipped)}/{len(drug_ids)} drugs skipped during recommendation.")
            if len(skipped) > len(drug_ids) * 0.05:  # >5% skipped is suspicious, not routine
                print("  This skip rate is high enough to suggest a systematic bug, not isolated data issues:")
                for drug, err in skipped[:10]:
                    print(f"    {drug}: {err}")

        if all_recs:
            tag = run_tag(embedding_dim, num_epochs, cv_k)
            out_path = output_dir / f"kge_recommendations_{model_name}_{tag}.csv"
            pd.concat(all_recs, ignore_index=True).to_csv(out_path, index=False)
            print(f"\nRecommendations saved to {out_path}")

    return recommenders

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train KGE recommender and evaluate")
    parser.add_argument('--quick', action='store_true',
                    help='Quick mode: single train/evaluate/recommend, no ablation or CV')
    parser.add_argument(
        '--input-dir',
        default=str(Path(__file__).parent.parent.parent / 'MedJsonify' / 'database' / 'output'),
        help='Directory containing indicated.csv, contraindicated.csv, drug_similar.csv, and disease_similar.csv',
    )
    parser.add_argument(
        '--output-dir',
        default=str(Path(__file__).parent / 'results'),
        help='Directory to save experiment results CSV',
    )
    parser.add_argument('--loo', action='store_true',
                    help='Leave-one-out evaluation (requires GPU for reasonable runtime)')
    
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Skip experiment sweep -- run only 'Full model' experiment with the given --models",
    )
    
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--top-k',  type=int, default=10)
    parser.add_argument('--cv-k',   type=int, default=5)
    parser.add_argument('--legacy-ablation-folds', action='store_true',
                        help='Reproduce the published ablation protocol (graph filtered and split per '
                             'configuration). Default: shared folds and test pairs for all configurations.')
    parser.add_argument('--seed',   type=int, default=0,
                        help='CV seed: fold assignment and per-fold training seeds (default 0). '
                             'Non-zero seeds write to a separate <output>_seed<N> folder.')
    parser.add_argument('--embedding-dim', type=int, default=64,
                     help='Embedding dimension for KGE models (default: 64)')
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ComplEx"],
        choices=["ComplEx", "RotatE", "TransE", "DistMult", "RGCN"],
        help="KGE models to train and compare (default: ComplEx RotatE TransE DistMult)",
    )
    parser.add_argument(
        "--benchmark",
        nargs="?",              # value is optional
        const="hetionet",       # what you get if --benchmark is passed with no value
        default=None,           # what you get if --benchmark is omitted entirely
        choices=[None, "hetionet", "medic", "pharmacotherapydb"],
        help="Run in benchmark mode. Bare --benchmark defaults to Hetionet "
            "(backward compatible); pass --benchmark pharmacotherapydb for the "
            "graded PharmacotherapyDB benchmark. Omit entirely for your own dataset.",
    )
    parser.add_argument(
        "--degree-stratify",
        action="store_true",
        help="Also evaluate each experiment split by disease degree (sparse/dense), "
             "using the already-trained model per fold -- no extra training cost. "
             "Written to cv_degree_results_incremental_*.csv in --output-dir.",
    )
    parser.add_argument(
        "--degree-threshold",
        type=int,
        default=None,
        help="Diseases with degree below this are 'sparse', at/above are 'dense'. "
             "Defaults to the median disease degree per fold if not given.",
    )

    parser.add_argument('--veto-eval', action='store_true',
                    help="Held-out veto evaluation on each fold's Full-model checkpoint")
    parser.add_argument('--veto-percentiles', type=float, nargs='+', default=[5, 10, 25, 50])
    parser.add_argument('--veto-random-reps', type=int, default=100)
    
    args = parser.parse_args()

    BASE       = Path(args.input_dir)
    OUTPUT_DIR = Path(args.output_dir)
    if args.benchmark:
        OUTPUT_DIR = OUTPUT_DIR / "benchmark" / args.benchmark
        INPUT_DIR  = BASE / "benchmark"
    elif args.loo:
        OUTPUT_DIR = OUTPUT_DIR / "loo"
        INPUT_DIR  = BASE / "dataset"
    else:
        OUTPUT_DIR = OUTPUT_DIR / "dataset"
        INPUT_DIR  = BASE / "dataset"       
    
    if args.seed != 0:                 # keep repeated-seed runs apart from the default run
        OUTPUT_DIR = OUTPUT_DIR.with_name(f"{OUTPUT_DIR.name}_seed{args.seed}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    run(
        indicated_csv=str(INPUT_DIR / 'indicated.csv'),
        contraindicated_csv=str(INPUT_DIR / 'contraindicated.csv'),
        drug_similar_csv=str(INPUT_DIR / 'drug_similar.csv'),
        disease_similar_csv=str(INPUT_DIR / 'disease_similar.csv'),
        models=args.models,
        skip_experiments=args.skip_experiments,
        embedding_dim=args.embedding_dim,
        num_epochs=args.epochs,
        top_k=args.top_k,
        cv_k=args.cv_k,
        output_dir=OUTPUT_DIR,
        quick=args.quick,
        loo=args.loo,
        benchmark=args.benchmark,   # None | "hetionet" | "pharmacotherapydb"
        degree_stratify=args.degree_stratify,
        degree_threshold=args.degree_threshold,
        seed=args.seed,
        legacy_ablation_folds=args.legacy_ablation_folds,
        veto_eval=args.veto_eval,
        veto_percentiles=args.veto_percentiles,
        veto_random_reps=args.veto_random_reps,
    )