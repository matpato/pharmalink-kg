###############################################################################
#                                                                             #
# @file: kge_dag.py                                                           #
# @description: Airflow DAG for Knowledge Graph Embedding training and        #
#               drug-disease recommendation                                   #
# @date: June 2026                                                            #
# @version: 1.0                                                               #
#                                                                             #
# Reads indicated.csv, contraindicated.csv, and similar.csv from the          #
# database output directory, trains a ComplEx KGE model via PyKEEN, runs      #
# 5-fold cross-validation, and produces:                                      #
#   - kge_metrics.csv         : MRR and Hits@10 per relation (80/20 split)   #
#   - kge_recommendations.csv : Top-10 disease recommendations per drug       #
#                                                                             #
###############################################################################

from datetime import datetime, timedelta
import logging
import os

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models.variable import Variable

# ---------------------------------------------------------------------------
# Default args
# ---------------------------------------------------------------------------

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2025, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

INPUT_DIR  = '/opt/airflow/input'   # indicated.csv + contraindicated.csv (from MedJsonify)
OUTPUT_DIR = '/opt/airflow/output'  # similar.csv (input), kge_metrics.csv, kge_recommendations.csv


# ---------------------------------------------------------------------------
# Task functions
# ---------------------------------------------------------------------------

def validate_inputs_task(**kwargs):
    """Check that all three input CSVs exist before running."""
    required = [
        os.path.join(INPUT_DIR,  'indicated.csv'),
        os.path.join(INPUT_DIR,  'contraindicated.csv'),
        os.path.join(OUTPUT_DIR, 'similar.csv'),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Required input files not found: {missing}\n"
            f"Run 5_similarity_dag first."
        )
    logging.info("Input files validated:")
    for p in required:
        logging.info(f"  {p}")


def load_and_build_graph_task(**kwargs):
    """Load CSVs, build the knowledge graph, and push stats to XCom."""
    from kge.kge_recommender import load_pairs_from_csvs, build_triples_factory

    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
        contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
        similar_csv=os.path.join(OUTPUT_DIR, 'similar.csv'),
    )

    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)

    logging.info(f"Graph built:")
    logging.info(f"  Entities:  {tf.num_entities}")
    logging.info(f"  Relations: {tf.num_relations}")
    logging.info(f"  Triples:   {tf.num_triples}")

    # Push counts to XCom for downstream tasks
    ti = kwargs['ti']
    ti.xcom_push(key='num_entities', value=tf.num_entities)
    ti.xcom_push(key='num_triples',  value=tf.num_triples)


def train_and_evaluate_task(**kwargs):
    """Train the KGE model (80/20 split) and save per-relation metrics."""
    from kge.kge_recommender import (
        load_pairs_from_csvs, build_triples_factory,
        train_recommender, evaluate_per_relation,
    )

    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
        contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
        similar_csv=os.path.join(OUTPUT_DIR, 'similar.csv'),
    )
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)

    logging.info("Training KGE model (ComplEx, 80/20 split, 200 epochs)...")
    rec = train_recommender(tf)

    logging.info("Evaluating per-relation metrics...")
    metrics_df = evaluate_per_relation(rec)
    metrics_path = os.path.join(OUTPUT_DIR, 'kge_metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)

    logging.info(f"Metrics saved to {metrics_path}")
    logging.info(f"\n{metrics_df.to_string(index=False)}")


def cross_validate_task(**kwargs):
    """Run 5-fold cross-validation and log mean ± std MRR / Hits@10."""
    from kge.kge_recommender import (
        load_pairs_from_csvs, build_triples_factory, cross_validate,
    )

    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
        contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
        similar_csv=os.path.join(OUTPUT_DIR, 'similar.csv'),
    )
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)

    logging.info("Running 5-fold cross-validation...")
    try:
        cv_summary = cross_validate(tf, k=5)
        logging.info(f"Cross-validation results (mean ± std across 5 folds):\n{cv_summary}")
    except Exception as e:
        logging.warning(f"Cross-validation skipped: {e}")


def generate_recommendations_task(**kwargs):
    """Generate top-10 disease recommendations for every drug and save CSV."""
    import pandas as pd
    from kge.kge_recommender import (
        load_pairs_from_csvs, build_triples_factory,
        train_recommender, recommend_for_drug,
    )

    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
        contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
        similar_csv=os.path.join(OUTPUT_DIR, 'similar.csv'),
    )
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)

    disease_ids = sorted(set(
        [d for _, d in indicated_pairs] + [d for _, d in contraindicated_pairs]
    ))
    drug_ids = sorted(set(
        [d for d, _ in indicated_pairs] + [d for d, _ in contraindicated_pairs]
    ))

    logging.info(f"Training model for recommendations ({len(drug_ids)} drugs, {len(disease_ids)} diseases)...")
    rec = train_recommender(tf)

    logging.info("Generating recommendations...")
    all_recs = []
    for drug in drug_ids:
        try:
            recs = recommend_for_drug(
                rec,
                drug=drug,
                candidate_diseases=disease_ids,
                top_k=10,
            )
            recs.insert(0, 'drug', drug)
            all_recs.append(recs)
        except Exception as e:
            logging.warning(f"Recommendation skipped for {drug}: {e}")

    if all_recs:
        recommendations_df = pd.concat(all_recs, ignore_index=True)
        recs_path = os.path.join(OUTPUT_DIR, 'kge_recommendations.csv')
        recommendations_df.to_csv(recs_path, index=False)
        logging.info(
            f"Recommendations saved to {recs_path} "
            f"({len(recommendations_df)} rows, {recommendations_df['drug'].nunique()} drugs)"
        )
        logging.info(f"Sample:\n{recommendations_df.head(10).to_string(index=False)}")
    else:
        logging.warning("No recommendations generated.")


def validate_outputs_task(**kwargs):
    """Check that output files were created."""
    import pandas as pd

    outputs = {
        'kge_metrics.csv':         os.path.join(OUTPUT_DIR, 'kge_metrics.csv'),
        'kge_recommendations.csv': os.path.join(OUTPUT_DIR, 'kge_recommendations.csv'),
    }
    for name, path in outputs.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found at {path}")
        df = pd.read_csv(path)
        logging.info(f"{name}: {len(df)} rows, columns: {list(df.columns)}")


# ---------------------------------------------------------------------------
# DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id='6_kge_dag',
    description='Train KGE model and generate drug-disease recommendations',
    schedule_interval=None,          # triggered manually or after similarity DAG
    start_date=datetime.now(),
    catchup=False,
    default_args=default_args,
    tags=['pharmalink', 'kge', 'pykeen', 'recommendations'],
) as dag:

    email_string = Variable.get("notification_email", default_var="admin@example.com")
    notification_emails = [e.strip() for e in email_string.split(',') if e.strip()]

    validate_inputs = PythonOperator(
        task_id='validate_inputs',
        python_callable=validate_inputs_task,
        email=notification_emails,
    )

    build_graph = PythonOperator(
        task_id='load_and_build_graph',
        python_callable=load_and_build_graph_task,
        provide_context=True,
        email=notification_emails,
    )

    train_evaluate = PythonOperator(
        task_id='train_and_evaluate',
        python_callable=train_and_evaluate_task,
        email=notification_emails,
        execution_timeout=timedelta(hours=2),
    )

    cross_validate = PythonOperator(
        task_id='cross_validate',
        python_callable=cross_validate_task,
        email=notification_emails,
        execution_timeout=timedelta(hours=3),
    )

    generate_recommendations = PythonOperator(
        task_id='generate_recommendations',
        python_callable=generate_recommendations_task,
        email=notification_emails,
        execution_timeout=timedelta(hours=2),
    )

    validate_outputs = PythonOperator(
        task_id='validate_outputs',
        python_callable=validate_outputs_task,
        email=notification_emails,
    )

    # Pipeline: validate → build graph → train+eval (parallel with CV) → recommendations → validate
    validate_inputs >> build_graph >> [train_evaluate, cross_validate]
    [train_evaluate, cross_validate] >> generate_recommendations >> validate_outputs
