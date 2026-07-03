###############################################################################
#                                                                             #
# @file: kge_recommender.py                                                   #
# @description: Knowledge-Graph-Embedding recommender for drug-disease data.  #
#                                                                             #
#               Both a single 80/20 split and k-fold cross-validation    #
#               are always run:                                               #
#                 - 80/20  -> produces the usable TrainedRecommender model    #
#                 - CV     -> produces robust per-relation MRR / Hits@10      #
#                            (mean ± std across folds) for reporting          #
#                                                                             #
# @date: June 2026                                                            #
# @version: 1.0                                                               #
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
import torch
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
from pykeen.triples.splitting import _get_cover_deterministic

import warnings
import logging

# suppress PyTorch and PyKEEN CPU warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*pin_memory.*")
logging.getLogger("pykeen.utils").setLevel(logging.ERROR)
logging.getLogger("torch_max_mem.api").setLevel(logging.ERROR)
logging.getLogger("pykeen.evaluation.evaluator").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------- #
# Constants
# ---------------------------------------------------------------------------- #

INDICATED       = "is_indicated"
CONTRAINDICATED = "is_contraindicated"
SIMILAR_TO         = "is_structurally_similar"   # drug-drug
DISEASE_SIMILAR_TO = "is_disease_similar"        # disease-disease

# ---------------------------------------------------------------------------- #
# 1. Load pairs from medjsonify CSVs
# ---------------------------------------------------------------------------- #

def _read_drug_disease_csv(path: str) -> pd.DataFrame:
    """
    Read a drug-disease CSV regardless of whether it has a header or not,
    and regardless of whether a relation column is present.
    Returns a DataFrame with exactly two columns: drugs, disease.
    """
    # peek at the first row to detect header
    first = pd.read_csv(path, nrows=1, header=None)
    has_header = isinstance(first.iloc[0, 0], str) and not first.iloc[0, 0].replace("_","").replace(":","").isdigit()

    df = pd.read_csv(path, header=0 if has_header else None)
    
    if df.shape[1] == 3:
        df = df.iloc[:, [0, 2]]

    if df.shape[1] != 2:
        raise ValueError(
            f"{path}: expected 2 or 3 columns, got {df.shape[1]}. "
            "File must be (drug, disease) or (drug, relation, disease)."
        )

    df.columns = ["drugs", "disease"]
    return df

def _read_similarity_csv(path: str) -> pd.DataFrame:
    """
    Read a similarity CSV regardless of whether it has a header or not.
    Returns a DataFrame with exactly two columns: drugsA, drugsB.
    Primary dataset: [drugsA, drugsB, tanimoto, morgan]  (with header)
    Hetionet:        [compoundA, compoundB]               (no header)
    """
    peek = pd.read_csv(path, nrows=1, header=None)
    has_header = isinstance(peek.iloc[0, 0], str) and not peek.iloc[0, 0].replace("_","").replace(":","").isdigit()
    df = pd.read_csv(path, header=0 if has_header else None)

    # keep only first two columns — drops tanimoto/morgan if present
    df = df.iloc[:, :2]
    df.columns = ["drugsA", "drugsB"]
    return df

def load_pairs_from_csvs(
    indicated_csv: str,
    contraindicated_csv: str,
    similar_csv: str,
    disease_similar_csv: str | None = None,
) -> tuple[list, list, list, list]:
    """
    Read CSVs and return (indicated, contraindicated, similar, disease_similar) pairs.
    Handles both primary dataset (with header) and Hetionet (no header) formats.
    Similarity pairs are deduplicated -- (A,B) and (B,A) are treated as the same.
    """

    def read_pairs(path: str) -> list[tuple[str, str]]:
        """Directed pairs -- keep as-is."""
        df = _read_drug_disease_csv(path)
        return list(zip(df.iloc[:, 0], df.iloc[:, 1]))

    def read_pairs_deduped(path: str) -> list[tuple[str, str]]:
        """Undirected pairs -- keep only canonical (A,B) where A <= B."""
        df = _read_similarity_csv(path)
        seen  = set()
        pairs = []
        for a, b in zip(df.iloc[:, 0], df.iloc[:, 1]):
            a, b = str(a), str(b)
            key  = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                pairs.append((a, b))
        return pairs

    indicated_pairs       = read_pairs(indicated_csv)
    contraindicated_pairs = read_pairs(contraindicated_csv)
    similar_pairs         = read_pairs_deduped(similar_csv)

    disease_similar_pairs = []
    if disease_similar_csv and Path(disease_similar_csv).exists():
        disease_similar_pairs = read_pairs_deduped(disease_similar_csv)

    return indicated_pairs, contraindicated_pairs, similar_pairs, disease_similar_pairs


# ---------------------------------------------------------------------------- #
# 2. Build the knowledge graph
# ---------------------------------------------------------------------------- #

def build_triples_factory(
    indicated_pairs: Iterable[tuple[str, str]],
    contraindicated_pairs: Iterable[tuple[str, str]],
    similar_pairs: Iterable[tuple[str, str]] | None = None,
    disease_similar_pairs: Iterable[tuple[str, str]] | None = None, 
) -> TriplesFactory:
    """
    Combine edge lists into a single labeled-triples knowledge graph
    with up to 3 relation types.
    """
    rows = []
    for drug, disease in indicated_pairs:
        rows.append((str(drug), INDICATED, str(disease)))
    for drug, disease in contraindicated_pairs:
        rows.append((str(drug), CONTRAINDICATED, str(disease)))
    if similar_pairs:
        for drugA, drugB in similar_pairs:
            rows.append((str(drugA), SIMILAR_TO, str(drugB)))
    if disease_similar_pairs:                                          
        for d1, d2 in disease_similar_pairs:
            rows.append((str(d1), DISEASE_SIMILAR_TO, str(d2)))

    if not rows:
        raise ValueError("No triples provided.")

    # check and remove duplicates
    total_before = len(rows)
    rows_unique = list(set(rows))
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
) -> TrainedRecommender:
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
            model_kwargs=dict(embedding_dim=embedding_dim),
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

K_VALUES = (5, 10)

def evaluate_per_relation(
    rec: TrainedRecommender,
    disease_ids: list[str] | None = None,
) -> pd.DataFrame:
    evaluator = RankBasedEvaluator(filtered=True)
    rows = []
    for relation in (INDICATED, CONTRAINDICATED):
        if relation not in rec.full_tf.relation_to_id:
            continue
        rel_id = rec.full_tf.relation_to_id[relation]
        mask = rec.testing_tf.mapped_triples[:, 1] == rel_id
        relation_triples = rec.testing_tf.mapped_triples[mask]
        if relation_triples.shape[0] == 0:
            continue

        # --- rank-based metrics ---
        import torch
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
                drug = _normalise_id(drug)  # guarantee colon form matches graph keys
    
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
# 6. Leave-one-out
# ---------------------------------------------------------------------------- #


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


def cross_validate(
    tf: TriplesFactory,
    relations: list[str] = [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO],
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
    experiment_name: str = "default",
) -> pd.DataFrame:
    """
    Train and evaluate across k coverage-safe folds.
    Returns per-relation MRR / Hits@10 as mean ± std across folds.
    """

    # Step 1 — filter to requested relations only
    mask = torch.isin(
        tf.mapped_triples[:, 1],
        torch.tensor([tf.relation_to_id[r] for r in relations if r in tf.relation_to_id])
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
    per_fold = []

    for fold_idx, (training_tf, testing_tf) in enumerate(folds):

        # --- shared train/test indicated pairs for ALS and BPR ---
        train_indicated = [(h, t) for h, r, t in
                           filtered.label_triples(training_tf.mapped_triples)
                           if r == INDICATED]
        test_indicated  = [(h, t) for h, r, t in
                           filtered.label_triples(testing_tf.mapped_triples)
                           if r == INDICATED]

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
            drug    = _normalise_id(drug)
            disease = _normalise_id(disease)
            test_relevant.setdefault(drug, set()).add(disease)
        eval_drugs = sorted(test_relevant)

        # --- KGE models ---
        for model_name in models:
            result = pipeline(
                    training=training_tf,
                    testing=testing_tf,
                    model=model_name,
                    model_kwargs=dict(embedding_dim=embedding_dim),
                    training_kwargs=dict(num_epochs=num_epochs, 
                                         use_tqdm=False,
                                         batch_size=1024,
                                         ),
                    evaluation_kwargs=dict(use_tqdm=False, ),                     
                    random_seed=random_seed + fold_idx,
                )
            rec = TrainedRecommender(
                model=result.model,
                full_tf=filtered,
                training_tf=training_tf,
                testing_tf=testing_tf,
            )
            fold_metrics = evaluate_per_relation(rec, disease_ids=disease_ids_fold)
            fold_metrics["fold"]  = fold_idx
            fold_metrics["model"] = model_name
            fold_metrics["k"] = k 
            fold_metrics["embedding_dim"] = embedding_dim
            fold_metrics["num_epochs"] = num_epochs
            fold_metrics["experiment"] = experiment_name   # add this line -- use your actual loop variable name
            per_fold.append(fold_metrics)
            print(f"    {model_name} done")

            # save after each fold/model
            if output_dir is not None:
                _save_incremental(per_fold, output_dir / f"cv_results_incremental_k{k}_dim{embedding_dim}_ep{num_epochs}.csv")
        
        if not benchmark:
            # --- ALS ---
            print("    Grid searching ALS...")
            als = best_implicit_model(AlternatingLeastSquares, ALS_GRID,
                                    train_matrix, train_indicated,
                                    drug_idx, disease_ids_fold, random_seed)
            # --- BPR ---
            print("    Grid searching BPR...")
            bpr = best_implicit_model(BayesianPersonalizedRanking, BPR_GRID,
                                    train_matrix, train_indicated,
                                    drug_idx, disease_ids_fold, random_seed)

            for model_name, implicit_model in [("ALS", als), ("BPR", bpr)]:
                mrr_scores, hits_scores = [], []
                for drug in eval_drugs:
                    if drug not in drug_idx:
                        continue
                    mrr, hits = implicit_mrr_hits(
                        implicit_model, drug, test_relevant[drug],
                        disease_ids_fold, train_matrix, drug_idx, disease_idx, k=10
                    )
                    mrr_scores.append(mrr)
                    hits_scores.append(hits)

                row = {
                    "relation": INDICATED,
                    "fold": fold_idx,
                    "model": model_name,
                    "experiment": experiment_name,
                    "k": k,
                    "embedding_dim": embedding_dim,
                    "num_epochs": num_epochs,
                    "MRR":     round(np.mean(mrr_scores), 3),
                    "Hits@10": round(np.mean(hits_scores), 3),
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
            ["MRR", "Hits@10", "P@5", "R@5", "NDCG@5", "P@10", "R@10", "NDCG@10"]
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
) -> pd.DataFrame:
    """
    Rank diseases for a given drug by indication score, vetoing any
    candidate whose contraindication score crosses the threshold.
    """
    if veto_threshold is None:
        veto_threshold = contraindication_threshold(rec)

    drug = _normalise_id(drug)  # ensure CHEBI:10023 not CHEBI_10023

    if drug not in rec.full_tf.entity_to_id:
        raise ValueError(f"Drug '{drug}' not found in graph. "
                         f"Known drugs (sample): {list(rec.full_tf.entity_to_id)[:5]}")
    
    indicated_pred = predict_target(
        model=rec.model, head=drug, relation=INDICATED, triples_factory=rec.full_tf
    )
    contra_pred = predict_target(
        model=rec.model, head=drug, relation=CONTRAINDICATED, triples_factory=rec.full_tf
    )

    indicated_df = indicated_pred.filter_triples(rec.full_tf).df if only_novel else indicated_pred.df
    contra_df    = contra_pred.filter_triples(rec.full_tf).df    if only_novel else contra_pred.df

    indicated_df = indicated_df.rename(columns={"score": "indicated_score"})
    contra_df    = contra_df.rename(columns={"score": "contraindicated_score"})

    merged = indicated_df.merge(
        contra_df[["tail_label", "contraindicated_score"]], on="tail_label", how="left"
    )
    merged["contraindicated_score"] = merged["contraindicated_score"].fillna(-np.inf)

    if candidate_diseases is not None:
        merged = merged[merged["tail_label"].isin(set(candidate_diseases))]

    merged["vetoed"]      = merged["contraindicated_score"] >= veto_threshold
    merged["recommended"] = ~merged["vetoed"]
    merged = merged.sort_values("indicated_score", ascending=False)

    merged = merged.rename(columns={"tail_label": "disease"})
    merged["drug"] = drug

    return merged[
        ["disease", "drug", "indicated_score", "contraindicated_score", "vetoed", "recommended"]
    ].head(top_k).reset_index(drop=True)


def _normalise_id(entity_id: str) -> str:
    """
    Normalise underscore separator to colon for known namespaces:
      CHEBI_10023  ->  CHEBI:10023
      DOID_1920    ->  DOID:1920
      DB00997      ->  DB00997      (unchanged)
    """
    entity_id = entity_id.strip()
    for prefix in ("CHEBI_", "DOID_"):
        if entity_id.startswith(prefix):
            return entity_id.replace("_", ":", 1)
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

def run(
    indicated_csv: str,
    contraindicated_csv: str,
    similar_csv: str,
    disease_similar_csv: str | None = None,
    models: list[str] = ["ComplEx"], 
    skip_experiments: bool = False,
    embedding_dim: int = 64,
    num_epochs: int = 200,
    top_k: int = 10,
    cv_k: int = 5,
    output_dir: Path = Path("results"),
    quick: bool = False,
    benchmark: bool = False,
) -> TrainedRecommender:
    """
    Full pipeline:
      1. Load CSVs
      2. Build knowledge graph
      3. k-fold cross-validation + experiment study 
      4. Train final model on full graph
    """
    # ensure output directory exists
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if benchmark:
        print("Benchmark mode: using Hetionet CSVs...")
        input_dir = Path(indicated_csv).parent
        # indicated 
        indicated_csv = str(input_dir/"hetionet_indicated.csv")
        # contraindicated 
        contraindicated_csv = str(input_dir/"hetionet_contraindicated.csv")                
        # drug-drug similarity -- compound_sim only
        similar_csv= str(input_dir / "hetionet_compound_sim.csv")

        # disease-disease similarity -- disease_sim goes to its own file
        disease_similar_csv =  str(input_dir / "hetionet_disease_sim.csv")
        
        print("Done. Proceeding with standard pipeline...")


    # 1. Load
    indicated_pairs, contraindicated_pairs, similar_pairs, disease_similar_pairs = load_pairs_from_csvs(
        indicated_csv, contraindicated_csv, similar_csv, disease_similar_csv, 
    )
    disease_ids = sorted(set(
        [d for _, d in indicated_pairs] + [d for _, d in contraindicated_pairs]
    ))
    drug_ids = sorted(set(
        [d for d, _ in indicated_pairs] + [d for d, _ in contraindicated_pairs]
    ))

    print(f"Indicated pairs:       {len(indicated_pairs)}")
    print(f"Contraindicated pairs: {len(contraindicated_pairs)}")
    print(f"Similarity drugs-pairs:      {len(similar_pairs)}")
    print(f"Similarity disease-pairs:    {len(disease_similar_pairs)}")
    print(f"Unique drugs:          {len(drug_ids)}")
    print(f"Unique diseases:       {len(disease_ids)}")

    drug_ids    = sorted({d for d, _ in indicated_pairs} | {d for d, _ in contraindicated_pairs})
    disease_ids = sorted({dis for _, dis in indicated_pairs} | {dis for _, dis in contraindicated_pairs})
    print(f"Unique drugs:    {len(drug_ids)}")
    print(f"Unique diseases: {len(disease_ids)}")

    # 2. Build graph
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs, disease_similar_pairs)
    print(f"\nGraph — entities: {tf.num_entities}, "
          f"relations: {tf.num_relations}, triples: {tf.num_triples}")
    
    # -----------------------------------------------------------------------
    # Quick mode
    # -----------------------------------------------------------------------
    if quick:
        print("\n[quick mode] Training single model...")
        rec = train_recommender(tf, models=['ComplEx'], num_epochs=num_epochs)

        print("\nPer-relation metrics:")
        metrics_df = evaluate_per_relation(rec, disease_ids=disease_ids)
        print(metrics_df.to_string(index=False))
        metrics_df.to_csv(output_dir / 'kge_metrics_quick.csv', index=False)

        rel_id = tf.relation_to_id[INDICATED]
        mask = tf.mapped_triples[:, 1] == rel_id
        first_drug_id = tf.mapped_triples[mask][0, 0].item()
        drug = tf.entity_id_to_label[first_drug_id]

        print(f"\nTop-{top_k} recommendations for {drug}:")
        recs = recommend_for_drug(rec, drug=drug, candidate_diseases=disease_ids, top_k=top_k)
        print(recs.to_string(index=False))
        recs.to_csv(output_dir / 'kge_recommendations_quick.csv', index=False)
        return rec

    # -----------------------------------------------------------------------
    # 3. k-fold cross-validation + experiment study
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"{cv_k}-FOLD CROSS-VALIDATION + EXPERIMENTS STUDY")
    print(f"{'='*60}")
    # Each entry: (experiment_name, relations_to_include, use_contraindication_veto)
    if benchmark:
        EXPERIMENTS = [
            ("Full model", [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO], True),
            ("No veto",    [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO], False),
        ]
    elif skip_experiments:
        EXPERIMENTS = [
            ("Full model", [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO], True),
        ]    
    else:
        EXPERIMENTS = [
            ("Full model",           [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO], True),
            ("No drug similarity",   [INDICATED, CONTRAINDICATED, DISEASE_SIMILAR_TO],             True),
            ("No disease similarity",[INDICATED, CONTRAINDICATED, SIMILAR_TO],                     True),
            ("No contraindication",  [INDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO],                  False),
            ("No veto",              [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO], False),
            ("Indication only",      [INDICATED],                                                  False),
        ]  

    all_cv_flat = []
    all_results = []
    for name, relations, use_veto in EXPERIMENTS:
        print(f"DEBUG: about to call cross_validate with output_dir={output_dir!r} (type={type(output_dir)})")   
        print(f"\n--- Experiment: {name} ---")
        try:
            cv_summary = cross_validate(
                tf,
                relations=relations,
                use_veto=use_veto,
                k=cv_k,
                models=models,
                embedding_dim=embedding_dim,
                num_epochs=num_epochs,
                disease_ids=disease_ids,
                output_dir=output_dir,
                benchmark=benchmark,
                experiment_name=name,
            )
            cv_flat = cv_summary.copy().reset_index()
            all_cv_flat.append(cv_flat)
            all_results.append(cv_summary)
            print(f"Experiment '{name}' completed")
            print(cv_summary)
        except Exception as e:
            print(f"Experiment '{name}' skipped: {e}")


    def _build_result_filename(benchmark, models, k, embedding_dim, num_epochs):
        if benchmark:
            base = "benchmark_results"
        else:
            base = "experiment_results"
        model_tag = "-".join(sorted(models))
        return f"{base}_{model_tag}_k{k}_dim{embedding_dim}_ep{num_epochs}.csv"

    result_filename = _build_result_filename(benchmark, models, cv_k, embedding_dim, num_epochs)
    experiment_path = output_dir / result_filename


    if all_cv_flat:
        pd.concat(all_cv_flat, ignore_index=True).to_csv(experiment_path, index=False)
        print(f"\nResults saved to {experiment_path}")

    
    mode = "Benchmark" if benchmark else "Experiment"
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
   
    recommenders = train_recommender(
        tf,
        models=models,
        embedding_dim=embedding_dim,
        num_epochs=num_epochs,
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
        for drug in drug_ids:
            try:
                recs = recommend_for_drug(
                    rec, drug=drug, candidate_diseases=disease_ids, top_k=top_k
                )
                recommended = recs[recs["recommended"]]
                recs["drug"] = drug

                # display-only mapping — never touches the model or IDs stored in CSV
                recs["disease"] = recs["disease"].map(lambda x: id_to_name.get(x, x))
                drug_display = id_to_name.get(drug, drug)

                vetoed_count = recs[recs["vetoed"] == True].shape[0]
                print(f"Vetoed recommendations: {vetoed_count}")

                all_recs.append(recs)
                print(f"\n{drug_display}: {len(recommended)} recommended disease(s)")
                if not recommended.empty:
                    print(recommended.to_string(index=False))
            except Exception as e:
                print(f"  {drug}: skipped ({e})")

        # save all recommendations
        if all_recs:
            tag = run_tag(embedding_dim, num_epochs,cv_k)   # no k -- full-graph model, not a fold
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
        default=str(Path(__file__).parent.parent.parent / 'MedJsonify' / '04_database' / 'output'),
        help='Directory containing indicated.csv, contraindicated.csv, similar.csv, and disease_similar.csv',
    )
    parser.add_argument(
        '--output-dir',
        default=str(Path(__file__).parent / 'results'),
        help='Directory to save experiment results CSV',
    )
    
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Skip experiment sweep -- run only 'Full model' experiment with the given --models",
    )
    
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--top-k',  type=int, default=10)
    parser.add_argument('--cv-k',   type=int, default=5)
    parser.add_argument('--embedding-dim', type=int, default=64,
                     help='Embedding dimension for KGE models (default: 64)')
    parser.add_argument(
        "--models",
        nargs="+",
        default=["RotatE"],
        choices=["ComplEx", "RotatE", "TransE", "DistMult"],
        help="KGE models to train and compare (default: RotatE)",
    )
    parser.add_argument('--benchmark', action='store_true',
        help='Hetionet benchmark mode: use pre-built Hetionet CSVs from input-dir/benchmark/'
    )
    
    args = parser.parse_args()

    BASE       = Path(args.input_dir)
    OUTPUT_DIR = Path(args.output_dir)
    if args.benchmark:
        OUTPUT_DIR = OUTPUT_DIR / "benchmark"
        INPUT_DIR  = BASE / "benchmark"
    else:
        OUTPUT_DIR = OUTPUT_DIR / "dataset"
        INPUT_DIR  = BASE / "dataset"       
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    run(
        indicated_csv=str(INPUT_DIR / 'indicated.csv'),
        contraindicated_csv=str(INPUT_DIR / 'contraindicated.csv'),
        similar_csv=str(INPUT_DIR / 'similar.csv'),
        disease_similar_csv=str(INPUT_DIR / 'disease_similar.csv'),
        models=args.models,
        skip_experiments=args.skip_experiments,
        embedding_dim=args.embedding_dim,
        num_epochs=args.epochs,
        top_k=args.top_k,
        cv_k=args.cv_k,
        output_dir=OUTPUT_DIR,
        quick=args.quick,
        benchmark=args.benchmark,
    )
