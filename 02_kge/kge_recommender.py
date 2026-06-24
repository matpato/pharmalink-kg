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

def evaluate_per_relation(rec: TrainedRecommender) -> pd.DataFrame:
    """
    Evaluate indication and contraindication prediction separately.
    Returns a DataFrame with n_test, MRR, and Hits@10 per relation.
    """
    evaluator = RankBasedEvaluator(filtered=True)
    rows = []
    for relation in (INDICATED, CONTRAINDICATED):
        if relation not in rec.full_tf.relation_to_id:
            continue
        rel_id           = rec.full_tf.relation_to_id[relation]
        mask             = rec.testing_tf.mapped_triples[:, 1] == rel_id
        relation_triples = rec.testing_tf.mapped_triples[mask]
        if relation_triples.shape[0] == 0:
            continue
        result = evaluator.evaluate(
            model=rec.model,
            mapped_triples=relation_triples,
            restrict_relations_to=[rel_id],
            additional_filter_triples=[rec.training_tf.mapped_triples],
            use_tqdm=False,
        )
        rows.append({
            "relation": relation,
            "n_test":   int(relation_triples.shape[0]),
            "MRR":      result.get_metric("both.realistic.inverse_harmonic_mean_rank"),
            "Hits@10":  result.get_metric("both.realistic.hits_at_10"),
        })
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
    k: int = 5,
    min_degree: int = 2,
    model_name: str = "ComplEx",
    embedding_dim: int = 64,
    num_epochs: int = 200,
    random_seed: int = 0,
) -> pd.DataFrame:
    """
    Train and evaluate across k coverage-safe folds.
    Returns per-relation MRR / Hits@10 as mean ± std across folds.
    """
    filtered = filter_min_degree(tf, min_degree=min_degree)
    print(f"After min_degree={min_degree} filtering: {filtered.num_entities} entities, "
          f"{filtered.num_triples} triples (from {tf.num_entities} / {tf.num_triples}).")

    folds    = coverage_safe_folds(filtered, k=k, random_state=random_seed)
    per_fold = []
    for fold_idx, (training_tf, testing_tf) in enumerate(folds):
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
        fold_metrics         = evaluate_per_relation(rec)
        fold_metrics["fold"] = fold_idx
        per_fold.append(fold_metrics)
        print(f"  fold {fold_idx} done")

    all_folds = pd.concat(per_fold, ignore_index=True)
    return (
        all_folds.groupby("relation")[["MRR", "Hits@10"]]
        .agg(["mean", "std"])
        .round(3)
    )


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
) -> TrainedRecommender:
    """
    Full pipeline:
      1. Load CSVs
      2. Build knowledge graph
      3. Train with 80/20 split  → evaluate per relation
      4. k-fold cross-validation → MRR / Hits@10 (mean ± std)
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

    # 3. 80/20 split + train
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

    # 4. k-fold cross-validation
    print(f"\n{'='*60}")
    print(f"{cv_k}-FOLD CROSS-VALIDATION")
    print(f"{'='*60}")
    try:
        cv_summary = cross_validate(
            tf,
            k=cv_k,
            model_name=model_name,
            embedding_dim=embedding_dim,
            num_epochs=num_epochs,
        )
        print(f"\nCross-validated per-relation metrics (mean / std across {cv_k} folds):")
        print(cv_summary)
    except Exception as e:
        print(f"Cross-validation skipped: {e}")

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
    parser.add_argument(
        '--input-dir',
        default=str(Path(__file__).parent.parent.parent / 'MedJsonify' / '04_database' / 'output'),
        help='Directory containing indicated.csv, contraindicated.csv, and similar.csv',
    )
    parser.add_argument('--model',  default='ComplEx', help='PyKEEN model name')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--top-k',  type=int, default=10)
    parser.add_argument('--cv-k',   type=int, default=5)
    args = parser.parse_args()

    BASE = Path(args.input_dir)
    run(
        indicated_csv=str(BASE / 'indicated.csv'),
        contraindicated_csv=str(BASE / 'contraindicated.csv'),
        similar_csv=str(BASE / 'similar.csv'),
        model_name=args.model,
        num_epochs=args.epochs,
        top_k=args.top_k,
        cv_k=args.cv_k,
    )
