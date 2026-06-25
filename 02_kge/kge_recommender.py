###############################################################################
#                                                                             #
# @file: kge_recommender.py                                                   #
# @description: Knowledge-Graph-Embedding recommender for drug-disease data.  #
#                                                                             #
#               Both a single 80/20 split and k-fold cross-validation are     #
#               always run:                                                   #
#                 - 80/20  → produces the usable TrainedRecommender model     #
#                 - CV     → produces robust per-relation MRR / Hits@10       #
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

# ---------------------------------------------------------------------------- #
# Constants
# ---------------------------------------------------------------------------- #

INDICATED       = "is_indicated"
CONTRAINDICATED = "is_contraindicated"
SIMILAR_TO      = "is_structurally_similar"

# ---------------------------------------------------------------------------- #
# 1. Load pairs from medjsonify CSVs
# ---------------------------------------------------------------------------- #

def load_pairs_from_csvs(
    indicated_csv: str,
    contraindicated_csv: str,
    similar_csv: str,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """
    Read the three output CSVs from the medjsonify pipeline and return
    three lists of (head, tail) pairs, one per relation type.

    indicated_csv      : columns [drugs, relation, disease]
    contraindicated_csv: columns [drugs, relation, disease]
    similar_csv        : columns [drugsA, drugsB, tanimoto, morgan]
                         Similarity is symmetric — both directions are added.
    """
    ind_df    = pd.read_csv(indicated_csv)
    contra_df = pd.read_csv(contraindicated_csv)
    sim_df    = pd.read_csv(similar_csv)

    indicated_pairs       = list(zip(ind_df["drugs"],    ind_df["disease"]))
    contraindicated_pairs = list(zip(contra_df["drugs"], contra_df["disease"]))

    similar_pairs: list[tuple[str, str]] = []
    for _, row in sim_df.iterrows():
        similar_pairs.append((str(row["drugsA"]), str(row["drugsB"])))
        similar_pairs.append((str(row["drugsB"]), str(row["drugsA"])))

    return indicated_pairs, contraindicated_pairs, similar_pairs


# ---------------------------------------------------------------------------- #
# 2. Build the knowledge graph
# ---------------------------------------------------------------------------- #

def build_triples_factory(
    indicated_pairs: Iterable[tuple[str, str]],
    contraindicated_pairs: Iterable[tuple[str, str]],
    similar_pairs: Iterable[tuple[str, str]] | None = None,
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

    if not rows:
        raise ValueError("No triples provided.")

    return TriplesFactory.from_labeled_triples(np.array(rows, dtype=str))


# ---------------------------------------------------------------------------- #
# 3. Train — 80/20 split
# ---------------------------------------------------------------------------- #

@dataclass
class TrainedRecommender:
    model: object
    full_tf: TriplesFactory
    training_tf: TriplesFactory
    testing_tf: TriplesFactory


def train_recommender(
    tf: TriplesFactory,
    model_name: str = "ComplEx",
    embedding_dim: int = 64,
    num_epochs: int = 200,
    train_test_split: tuple[float, float] = (0.8, 0.2),
    random_seed: int = 42,
) -> TrainedRecommender:
    """
    Split the graph 80/20 and train a KGE model.
    Falls back to training on the full graph if the split is not feasible
    (too few triples to guarantee entity/relation coverage in both splits).
    """
    try:
        training_tf, testing_tf = tf.split(list(train_test_split), random_state=random_seed)
        result = pipeline(
            training=training_tf,
            testing=testing_tf,
            model=model_name,
            model_kwargs=dict(embedding_dim=embedding_dim),
            training_kwargs=dict(num_epochs=num_epochs, use_tqdm=False),
            random_seed=random_seed,
        )
        print(f"[{model_name}] MRR (both.realistic): "
              f"{result.get_metric('both.realistic.inverse_harmonic_mean_rank'):.3f}")
        return TrainedRecommender(
            model=result.model,
            full_tf=tf,
            training_tf=training_tf,
            testing_tf=testing_tf,
        )
    except ValueError as e:
        print(f"Real split not feasible ({e}); training on full graph instead.")
        result = pipeline(
            training=tf,
            testing=tf,
            model=model_name,
            model_kwargs=dict(embedding_dim=embedding_dim),
            training_kwargs=dict(num_epochs=num_epochs, use_tqdm=False),
            random_seed=random_seed,
        )
        return TrainedRecommender(
            model=result.model,
            full_tf=tf,
            training_tf=tf,
            testing_tf=tf,
        )


# ---------------------------------------------------------------------------- #
# 4. Evaluate per relation
# ---------------------------------------------------------------------------- #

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
        disease_entity_ids = (
            [rec.full_tf.entity_to_id[d] for d in disease_ids 
            if d in rec.full_tf.entity_to_id]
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
# 5. k-fold cross-validation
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
    from pykeen.triples.splitting import _get_cover_deterministic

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
    relations: list[str] = [INDICATED, CONTRAINDICATED, SIMILAR_TO],
    use_veto: bool = True,
    k: int = 5,
    min_degree: int = 2,
    models: list[str] = ["ComplEx", "RotatE"],
    embedding_dim: int = 64,
    num_epochs: int = 200,
    random_seed: int = 0,
    disease_ids: list[str] | None = None,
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

    # Step 3 — everything else unchanged, uses filtered which is now ablation-aware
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
            test_relevant.setdefault(drug, set()).add(disease)
        eval_drugs = sorted(test_relevant)

         # --- KGE models ---
        for model_name in models:
            result = pipeline(
                    training=training_tf,
                    testing=testing_tf,
                    model=model_name,
                    model_kwargs=dict(embedding_dim=embedding_dim),
                    training_kwargs=dict(num_epochs=num_epochs, use_tqdm=False),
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
            per_fold.append(fold_metrics)
            print(f"    {model_name} done")

        # --- ALS ---
        als = AlternatingLeastSquares(factors=32, regularization=0.1,
                                      iterations=50, random_state=random_seed)
        als.fit(train_matrix, show_progress=False)

        # --- BPR ---
        bpr = BayesianPersonalizedRanking(factors=32, iterations=200,
                                          random_state=random_seed)
        bpr.fit(train_matrix, show_progress=False)

        for model_name, implicit_model in [("ALS", als), ("BPR", bpr)]:
            for k_val in K_VALUES:
                p_scores, r_scores, n_scores = [], [], []
                for drug in eval_drugs:
                    if drug not in drug_idx:
                        continue
                    uidx = drug_idx[drug]
                    ids, _ = implicit_model.recommend(
                        uidx, train_matrix[uidx],
                        N=k_val, filter_already_liked_items=True
                    )
                    predicted = [disease_ids_fold[i] for i in ids]
                    p, r, n = precision_recall_ndcg_at_k(predicted, test_relevant[drug], k_val)
                    p_scores.append(p)
                    r_scores.append(r)
                    n_scores.append(n)
                per_fold.append({
                    "relation": INDICATED,
                    "fold": fold_idx,
                    "model": model_name,
                    f"P@{k_val}":    round(np.mean(p_scores), 3),
                    f"R@{k_val}":    round(np.mean(r_scores), 3),
                    f"NDCG@{k_val}": round(np.mean(n_scores), 3),
                })
        print(f"    ALS/BPR done")

    all_folds = pd.concat(per_fold, ignore_index=True)
    summary = (
        all_folds.groupby(["model", "relation"])[["MRR", "Hits@10", "P@5", "R@5", "NDCG@5", "P@10", "R@10", "NDCG@10"]]
        .agg(["mean", "std"])
        .round(3)
    )
    return summary


# ---------------------------------------------------------------------------- #
# 6. Contraindication veto threshold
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
# 7. Recommend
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

    return merged[
        ["tail_label", "indicated_score", "contraindicated_score", "vetoed", "recommended"]
    ].rename(columns={"tail_label": "disease"}).head(top_k).reset_index(drop=True)


# ---------------------------------------------------------------------------- #
# 8. Standalone entry point — runs both 80/20 and CV
# ---------------------------------------------------------------------------- #

def run(
    indicated_csv: str,
    contraindicated_csv: str,
    similar_csv: str,
    model_name: str = "ComplEx",
    embedding_dim: int = 64,
    num_epochs: int = 200,
    top_k: int = 10,
    cv_k: int = 5,
    output_dir: Path = Path("results"),
    quick: bool = False
) -> TrainedRecommender:
    """
    Full pipeline:
      1. Load CSVs
      2. Build knowledge graph
      3. k-fold cross-validation → MRR / Hits@10 (mean ± std)
      4. Train with 80/20 split  → evaluate per relation
      5. Recommend for each drug

    Returns the TrainedRecommender from the 80/20 split so callers can
    invoke recommend_for_drug() on specific drugs afterwards.
    """
    # 1. Load
    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        indicated_csv, contraindicated_csv, similar_csv
    )
    disease_ids = sorted(set(
        [d for _, d in indicated_pairs] + [d for _, d in contraindicated_pairs]
    ))
    drug_ids = sorted(set(
        [d for d, _ in indicated_pairs] + [d for d, _ in contraindicated_pairs]
    ))

    print(f"Indicated pairs:       {len(indicated_pairs)}")
    print(f"Contraindicated pairs: {len(contraindicated_pairs)}")
    print(f"Similarity pairs:      {len(similar_pairs)}")
    print(f"Unique drugs:          {len(drug_ids)}")
    print(f"Unique diseases:       {len(disease_ids)}")

    # 2. Build graph
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)
    print(f"\nGraph — entities: {tf.num_entities}, "
          f"relations: {tf.num_relations}, triples: {tf.num_triples}")

    if quick:
        # single train + evaluate + recommend
        print("\n[quick mode] Training single model...")
        rec = train_recommender(tf, model_name=model_name, num_epochs=num_epochs)

        print("\nPer-relation metrics:")
        metrics_df = evaluate_per_relation(rec)
        print(metrics_df.to_string(index=False))
        metrics_df.to_csv(output_dir / 'kge_metrics.csv', index=False)

        # use first drug that actually has indications
        rel_id = tf.relation_to_id[INDICATED]
        mask = tf.mapped_triples[:, 1] == rel_id
        first_drug_id = tf.mapped_triples[mask][0, 0].item()
        drug = tf.entity_id_to_label[first_drug_id]

        print(f"\nTop-{top_k} recommendations for {drug}:") 
        recs = recommend_for_drug(rec, drug=drug, candidate_diseases=disease_ids, top_k=top_k)
        print(recs.to_string(index=False))
        recs.to_csv(output_dir / 'kge_recommendations.csv', index=False)
        return
    

    # 3. k-fold cross-validation + ablation study
    print(f"\n{'='*60}")
    print(f"{cv_k}-FOLD CROSS-VALIDATION + ABLATION STUDY")
    print(f"{'='*60}")

    ABLATIONS = [
        ("Full model",          [INDICATED, CONTRAINDICATED, SIMILAR_TO], True),
        ("No drug similarity",  [INDICATED, CONTRAINDICATED],             True),
        ("No contraindication", [INDICATED, SIMILAR_TO],                  False),
        ("No veto",             [INDICATED, CONTRAINDICATED, SIMILAR_TO], False),
        ("Indication only",     [INDICATED],                              False),
    ]

    all_results = []
    for name, relations, use_veto in ABLATIONS:
        print(f"\n--- Ablation: {name} ---")
        try:
            cv_summary = cross_validate(
                tf,
                relations=relations,
                use_veto=use_veto,
                k=cv_k,
                models=["ComplEx", "RotatE"],
                embedding_dim=embedding_dim,
                num_epochs=num_epochs,
                disease_ids=disease_ids,
            )
            cv_summary.insert(0, "ablation", name)
            all_results.append(cv_summary)
            print(cv_summary)
        except Exception as e:
            print(f"Ablation '{name}' skipped: {e}")

    print(f"\n{'='*60}")
    print("FINAL ABLATION COMPARISON")
    print(f"{'='*60}")
    print(pd.concat(all_results))
    final_results = pd.concat(all_results)
    # flatten multi-level columns: ("MRR", "mean") -> "MRR_mean"
    final_results.columns = ["_".join(col).strip("_") for col in final_results.columns]
    final_results = final_results.reset_index()

    output_path = output_dir / "ablation_results.csv"
    final_results.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")


    # 4. 80/20 split + train
    print(f"\n{'='*60}")
    print("80/20 SPLIT")
    print(f"{'='*60}")
    rec = train_recommender(
        tf,
        model_name=model_name,
        embedding_dim=embedding_dim,
        num_epochs=num_epochs,
    )
    print("\nPer-relation test metrics (80/20):")
    print(evaluate_per_relation(rec).to_string(index=False))

    # 5. Recommendations using the 80/20 model
    print(f"\n{'='*60}")
    print(f"RECOMMENDATIONS (top {top_k})")
    print(f"{'='*60}")
    for drug in drug_ids:
        try:
            recs        = recommend_for_drug(rec, drug=drug, candidate_diseases=disease_ids, top_k=top_k)
            recommended = recs[recs["recommended"]]
            print(f"\n{drug}: {len(recommended)} recommended disease(s)")
            if not recommended.empty:
                print(recommended.to_string(index=False))
        except Exception as e:
            print(f"  {drug}: skipped ({e})")

    return rec


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train KGE recommender and evaluate")
    parser.add_argument('--quick', action='store_true',
                    help='Quick mode: single train/evaluate/recommend, no ablation or CV')
    parser.add_argument(
        '--input-dir',
        default=str(Path(__file__).parent.parent.parent / 'MedJsonify' / '04_database' / 'output'),
        help='Directory containing indicated.csv, contraindicated.csv, and similar.csv',
    )
    parser.add_argument(
        '--output-dir',
        default=str(Path(__file__).parent / 'results'),
        help='Directory to save ablation results CSV',
    )
    parser.add_argument('--model',  default='ComplEx', help='PyKEEN model name')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--top-k',  type=int, default=10)
    parser.add_argument('--cv-k',   type=int, default=5)
    args = parser.parse_args()

    BASE       = Path(args.input_dir)
    OUTPUT_DIR = Path(args.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run(
        indicated_csv=str(BASE / 'indicated.csv'),
        contraindicated_csv=str(BASE / 'contraindicated.csv'),
        similar_csv=str(BASE / 'similar.csv'),
        model_name=args.model,
        num_epochs=args.epochs,
        top_k=args.top_k,
        cv_k=args.cv_k,
        output_dir=OUTPUT_DIR,
        quick=args.quick
    )
