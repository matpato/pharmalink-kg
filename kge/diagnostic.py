"""
KGE hyperparameter diagnostic sweep.

Calls cross_validate() from kge_recommender with the same protocol as the
main experiments -- same CV folds, same evaluation, same metrics -- so the
output is directly comparable to the experiments_results CSV.

Runs a FULL grid over --epochs x --dims (every embedding_dim at every
num_epochs), rather than a two-stage "sweep epochs, pick one best, then
sweep dims only at that value" search. The two-stage version silently let
weak/irrelevant models (ComplEx, RGCN, and non-epoch-dependent baselines
like ALS/BPR) drag the "best epoch" pick away from what your strongest
models (e.g. RotatE, DistMult) actually preferred. With the full grid you
just filter the resulting CSV per model afterward -- e.g.
    df[df.num_epochs == 1200]         # dim sweep at a fixed epoch
    df[df.embedding_dim == 64]        # epoch sweep at a fixed dim
    df[df.model == "RotatE"]          # per-model view

Extend to other models by passing --models RotatE DistMult etc.
Use --benchmark to skip the ALS/BPR grid search baseline inside
cross_validate() -- they don't depend on embedding_dim/num_epochs at all,
so recomputing them at every grid point is pure wasted time if you already
have their numbers from one run.

Usage
-----
  sudo docker run --rm \\
      --entrypoint /bin/bash \\
      -v $INPUT:/data \\
      -v $OUTPUT/diagnostic:/output/diagnostic \\
      -v $PHARMALINK/kge:/opt/airflow/dags/kge \\
      pharmalink-kg:latest \\
      -c "pip install 'pandas==2.2.0' --quiet --no-deps && \\
          python3 /opt/airflow/dags/kge/diagnostic.py \\
          --input-dir /data \\
          --output-dir /output/diagnostic \\
          --models ComplEx RotatE TransE DistMult RGCN \\
          --epochs 800 1200 1500 \\
          --dims 64 128 256"

    export INPUT=$(pwd)/standalone/input/dataset
    export OUTPUT=$(pwd)/standalone/output/diagnostic_$(date +%Y%m%d_%H%M%S)
    export PHARMALINK=$(pwd)

    mkdir -p $OUTPUT/diagnostic
    chmod 777 $OUTPUT/diagnostic
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KGE hyperparameter diagnostic sweep using cross_validate() "
                     "over a full epochs x embedding_dim grid."
    )
    # directories
    parser.add_argument("--input-dir",  type=Path, default=Path("/data"),
                        help="Directory with CSVs and kge_recommender.py. Default: /data")
    parser.add_argument("--output-dir", type=Path, default=Path("/output/diagnostic"),
                        help="Where CSVs and diagnostic.log are saved. Default: /output/diagnostic")

    # models -- ComplEx only by default, easy to extend
    parser.add_argument("--models", nargs="+", default=["ComplEx"],
                        metavar="MODEL",
                        help="Models to sweep. Default: ComplEx")

    # grid
    parser.add_argument("--epochs", nargs="+", type=int,
                        default=[300, 500, 800, 1200, 1500],
                        metavar="N",
                        help="Epoch counts to sweep. Default: 300 500 800 1200 1500")
    parser.add_argument("--dims", nargs="+", type=int, default=[64, 128, 256],
                        metavar="D",
                        help="Embedding dims to sweep. Default: 64 128 256")

    # cross_validate parameters -- must match main experiments
    parser.add_argument("--k-folds",    type=int,   default=5)
    parser.add_argument("--min-degree", type=int,   default=2)
    parser.add_argument("--seed",       type=int,   default=0)
    parser.add_argument("--benchmark",  action="store_true",
                        help="Skip BOTH the ALS and BPR grid-search baselines "
                             "inside cross_validate() at every grid point (they "
                             "don't depend on embedding_dim/num_epochs, so "
                             "recomputing them per grid point is wasted time).")
    parser.add_argument("--skip-als",   action="store_true",
                        help="Skip only ALS (keep BPR) inside cross_validate() "
                             "at every grid point. Ignored if --benchmark is set, "
                             "since --benchmark already skips both.")

    # CSV filenames (relative to --input-dir)
    parser.add_argument("--indicated-csv",       default="indicated.csv")
    parser.add_argument("--contraindicated-csv",  default="contraindicated.csv")
    parser.add_argument("--drug-similar-csv",          default="drug_similar.csv")
    parser.add_argument("--disease-similar-csv",  default="disease_similar.csv")

    parser.add_argument("--dataset-tag", default="dataset",
                    help="Short label for the input dataset, used in log/output filenames "
                         "(e.g. 'hetionet', 'pharmacotherapydb', 'dataset').")
    
    return parser.parse_args()


def setup_logging(output_dir: Path, models: list[str], dataset_tag: str) -> tuple[logging.Logger, Path]:
    import datetime
    models_tag = "_".join(models)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = output_dir / f"diagnostic_{dataset_tag}_{models_tag}{timestamp}.log"
    fmt      = "%(asctime)s | %(levelname)-8s | %(message)s"
    datefmt  = "%Y-%m-%d %H:%M:%S"

    logger = logging.getLogger("diagnostic")
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt, datefmt))

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(fmt, datefmt))

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info(f"Logging to {log_path}")
    return logger, log_path


def run_sweep_point(
    tf,
    embedding_dim: int,
    num_epochs: int,
    args: argparse.Namespace,
    relations: list[str],
    disease_ids: list[str],
    log: logging.Logger,
):
    """
    Single call to cross_validate() for one (embedding_dim, num_epochs) point.
    Returns the DataFrame with embedding_dim and num_epochs columns added.
    Never raises: a failure for this grid point (e.g. RGCN running out of
    memory at a large dim) is logged and an empty DataFrame is returned, so
    one bad point doesn't take down the rest of the grid.
    """
    import pandas as pd
    from kge_recommender import cross_validate

    log.info(f"  models={args.models} | embedding_dim={embedding_dim} | "
             f"num_epochs={num_epochs} | k={args.k_folds}")
    t0 = time.time()

    try:
        cv_summary = cross_validate(
            tf,
            relations=relations,
            use_veto=True,           # Full model config
            k=args.k_folds,
            min_degree=args.min_degree,
            models=args.models,
            embedding_dim=embedding_dim,
            num_epochs=num_epochs,
            random_seed=args.seed,
            disease_ids=disease_ids,
            output_dir=args.output_dir,
            benchmark=args.benchmark,
            experiments_name=f"dim{embedding_dim}_ep{num_epochs}",
            include_als=not args.skip_als,
        )
    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        log.error(f"  GRID POINT FAILED (embedding_dim={embedding_dim}, "
                  f"num_epochs={num_epochs}) after {elapsed}s: {e!r}")
        return pd.DataFrame()

    elapsed = round(time.time() - t0, 1)
    cv_summary["embedding_dim"] = embedding_dim
    cv_summary["num_epochs"]    = num_epochs
    cv_summary["train_seconds"] = elapsed

    log.info(f"  Done in {elapsed}s")
    for _, row in cv_summary.iterrows():
        log.info(
            f"  [{row.get('model','?')}][{row.get('relation','?')}] "
            f"MRR={row.get('MRR_mean',float('nan')):.4f}±{row.get('MRR_std',float('nan')):.4f} | "
            f"Hits@10={row.get('Hits@10_mean',float('nan')):.4f}±{row.get('Hits@10_std',float('nan')):.4f} | "
            f"P@5={row.get('P@5_mean',float('nan')):.4f} | "
            f"R@5={row.get('R@5_mean',float('nan')):.4f} | "
            f"NDCG@5={row.get('NDCG@5_mean',float('nan')):.4f} | "
            f"P@10={row.get('P@10_mean',float('nan')):.4f} | "
            f"R@10={row.get('R@10_mean',float('nan')):.4f} | "
            f"NDCG@10={row.get('NDCG@10_mean',float('nan')):.4f}"
        )
    return cv_summary


def main() -> None:
    args = parse_args()

    # make --input-dir importable
    sys.path.insert(0, str(args.input_dir))

    import pandas as pd
    from kge_recommender import (
        load_pairs_from_csvs,
        build_triples_factory,
        INDICATED,
        CONTRAINDICATED,
        DRUG_SIMILAR_TO,
        DISEASE_SIMILAR_TO,
    )

    # create output dir (and any parents) -- /output must be mounted
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        raise RuntimeError(
            f"Cannot create '{args.output_dir}'.\n"
            "Make sure the host directory exists and is mounted:\n"
            "  mkdir -p $OUTPUT\n"
            "  sudo docker run ... -v $OUTPUT:/output ..."
        )

    dataset_tag = args.dataset_tag or args.input_dir.name or "data"
    log, log_path = setup_logging(args.output_dir, args.models, dataset_tag)
    log.info("=" * 60)
    log.info("KGE hyperparameter diagnostic sweep (full grid)")
    log.info(f"  models:     {args.models}")
    log.info(f"  epochs:     {args.epochs}")
    log.info(f"  dims:       {args.dims}")
    log.info(f"  k-folds:    {args.k_folds}")
    log.info(f"  min-degree: {args.min_degree}")
    log.info(f"  benchmark (skip ALS+BPR): {args.benchmark}")
    log.info(f"  skip-als (keep BPR):      {args.skip_als and not args.benchmark}")
    log.info(f"  input-dir:  {args.input_dir}")
    log.info(f"  output-dir: {args.output_dir}")
    log.info("NOTE: uses cross_validate() -- output is directly comparable "
             "to experiments_results CSV.")
    log.info("=" * 60)

    # ---- Load data ----
    indicated_csv       = args.input_dir / args.indicated_csv
    contraindicated_csv = args.input_dir / args.contraindicated_csv
    drug_similar_csv         = args.input_dir / args.drug_similar_csv
    disease_similar_csv = args.input_dir / args.disease_similar_csv

    log.info("Loading data...")
    indicated_pairs, contraindicated_pairs, drug_similar_pairs, disease_similar_pairs = \
        load_pairs_from_csvs(
            str(indicated_csv), str(contraindicated_csv),
            str(drug_similar_csv),   str(disease_similar_csv),
        )

    drug_ids = sorted(
        {d for d, _ in indicated_pairs} | {d for d, _ in contraindicated_pairs}
    )
    disease_ids = sorted(
        {dis for _, dis in indicated_pairs} | {dis for _, dis in contraindicated_pairs}
    )
    log.info(f"Drugs: {len(drug_ids)} | Diseases: {len(disease_ids)}")
    log.info(f"Indicated: {len(indicated_pairs)} | Contraindicated: {len(contraindicated_pairs)}")
    log.info(f"Drug similarity: {len(drug_similar_pairs)} | Disease similarity: {len(disease_similar_pairs)}")

    relation_pairs = {
        INDICATED: indicated_pairs,
        CONTRAINDICATED: contraindicated_pairs,
        DRUG_SIMILAR_TO: drug_similar_pairs,
        DISEASE_SIMILAR_TO: disease_similar_pairs or [],
    }

    tf = build_triples_factory(relation_pairs)
    log.info(f"Graph | entities: {tf.num_entities} | triples: {tf.num_triples}")

    # Full model relations -- same as main experiments
    relations = [INDICATED, CONTRAINDICATED, DRUG_SIMILAR_TO, DISEASE_SIMILAR_TO]

    grid_points = [(e, d) for e in args.epochs for d in args.dims]
    total_runs = len(grid_points)
    log.info(f"Total grid points: {total_runs} "
             f"({len(args.epochs)} epochs x {len(args.dims)} dims, "
             f"each = {args.k_folds} folds x {len(args.models)} model(s))")

    # ---- Full grid: every (num_epochs, embedding_dim) combination ----
    log.info("-" * 60)
    log.info("FULL GRID -- epochs x embedding_dim")
    log.info("-" * 60)

    all_rows = []
    failed_points = []
    run_idx = 0
    for n_epochs in args.epochs:
        for dim in args.dims:
            run_idx += 1
            log.info(f"[Grid | Run {run_idx}/{total_runs}] "
                     f"num_epochs={n_epochs} | embedding_dim={dim}")
            df = run_sweep_point(tf, dim, n_epochs, args, relations, disease_ids, log)
            if df.empty:
                failed_points.append((n_epochs, dim))
            else:
                all_rows.append(df)
            log.info(f"[Grid | Run {run_idx}/{total_runs}] done\n")

            # save incrementally after every point, so a crash partway
            # through an overnight run doesn't lose everything collected
            # so far
            if all_rows:
                partial = pd.concat(all_rows, ignore_index=True)
                models_tag = "_".join(args.models)
                partial_path = args.output_dir / f"{models_tag}_full_grid_partial.csv"
                partial.to_csv(partial_path, index=False)

    if not all_rows:
        log.error("Every grid point failed -- no results to save. "
                   "Check the errors logged above.")
        return

    grid = pd.concat(all_rows, ignore_index=True)
    models_tag = "_".join(args.models)
    out = args.output_dir / f"{models_tag}_full_grid.csv"
    grid.to_csv(out, index=False)
    log.info(f"Full grid saved -> {out}")

    if failed_points:
        log.warning(f"{len(failed_points)}/{total_runs} grid points failed "
                    f"and are missing from the output: {failed_points}")

    # ---- Quick summary: best (epochs, dim) per model on is_indicated ----
    indicated = grid[(grid["relation"] == INDICATED) & (grid["model"].isin(args.models))]
    if not indicated.empty:
        log.info("-" * 60)
        log.info("Best (num_epochs, embedding_dim) per model, by MRR_mean on is_indicated:")
        for model_name, sub in indicated.groupby("model"):
            best_row = sub.loc[sub["MRR_mean"].idxmax()]
            log.info(f"  {model_name}: epochs={int(best_row['num_epochs'])}, "
                     f"dim={int(best_row['embedding_dim'])}, "
                     f"MRR_mean={best_row['MRR_mean']:.4f} ± {best_row['MRR_std']:.4f}")
        log.info("-" * 60)

    log.info("=" * 60)
    log.info(f"Sweep complete. Log -> {log_path}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()