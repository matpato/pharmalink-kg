###############################################################################
#                                                                             #
# @file: pharmalink_dag.py                                                    #
# @description: Master DAG that runs the full pharmalink-kg pipeline          #
#               similarity → KGE, in the correct order                       #
# @date: June 2026                                                            #
# @version: 1.0                                                               #
#                                                                             #
# Instead of triggering child DAGs (which has timing/state issues), this      #
# master DAG imports and runs all task functions directly, giving full        #
# visibility and reliable sequencing in a single DAG run.                    #
#                                                                             #
###############################################################################

from datetime import datetime, timedelta
import logging
import os

from airflow import DAG
from airflow.models.variable import Variable
from airflow.operators.python import PythonOperator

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

INPUT_DIR  = '/opt/airflow/input'   # indicated.csv + contraindicated.csv (from MedJsonify) and similar.csv
OUTPUT_DIR = '/opt/airflow/output'  # kge_metrics.csv, kge_recommendations.csv, ablation_results.csv

# ---------------------------------------------------------------------------
# Task functions — similarity
# ---------------------------------------------------------------------------

def validate_similarity_inputs(**kwargs):
    required = [
        os.path.join(INPUT_DIR, 'indicated.csv'),
        os.path.join(INPUT_DIR, 'contraindicated.csv'),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Required input files not found: {missing}\n"
            "Run the MedJsonify pipeline first."
        )
    logging.info("Similarity inputs validated.")


def compute_similarity(**kwargs):
    from similarities.structural_similarity import compute_similar_csv

    result = compute_similar_csv(
        indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
        contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
        output_path=os.path.join(INPUT_DIR, 'similar.csv'),
    )
    logging.info(f"Similarity done: {len(result)} pairs written.")


def validate_similarity_output(**kwargs):
    import pandas as pd
    path = os.path.join(INPUT_DIR, 'similar.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"similar.csv not found at {path}")
    df = pd.read_csv(path)
    logging.info(f"similar.csv: {len(df)} rows — {list(df.columns)}")


# ---------------------------------------------------------------------------
# Task functions — KGE
# ---------------------------------------------------------------------------

def validate_kge_inputs(**kwargs):
    required = [
        os.path.join(INPUT_DIR,  'indicated.csv'),
        os.path.join(INPUT_DIR,  'contraindicated.csv'),
        os.path.join(INPUT_DIR, 'similar.csv'),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Required KGE input files not found: {missing}")
    logging.info("KGE inputs validated.")


def train_and_evaluate(**kwargs):
    from kge.kge_recommender import (
        load_pairs_from_csvs, build_triples_factory,
        train_recommender, evaluate_per_relation,
    )
    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        os.path.join(INPUT_DIR,  'indicated.csv'),
        os.path.join(INPUT_DIR,  'contraindicated.csv'),
        os.path.join(INPUT_DIR, 'similar.csv'),
    )
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)
    logging.info(f"Graph: {tf.num_entities} entities, {tf.num_triples} triples")

    rec = train_recommender(tf)
    metrics_df = evaluate_per_relation(rec)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'kge_metrics.csv'), index=False)
    logging.info(f"Metrics:\n{metrics_df.to_string(index=False)}")


def cross_validate(**kwargs):
    from kge.kge_recommender import (
        load_pairs_from_csvs, build_triples_factory, cross_validate as cv,
        INDICATED, CONTRAINDICATED, SIMILAR_TO,
    )
    import pandas as pd

    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        os.path.join(INPUT_DIR,  'indicated.csv'),
        os.path.join(INPUT_DIR,  'contraindicated.csv'),
        os.path.join(INPUT_DIR, 'similar.csv'),
    )
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)
    ABLATIONS = [
        ("Full model",          [INDICATED, CONTRAINDICATED, SIMILAR_TO], True),
        ("No drug similarity",  [INDICATED, CONTRAINDICATED],             True),
        ("No contraindication", [INDICATED, SIMILAR_TO],                  False),
        ("No veto",             [INDICATED, CONTRAINDICATED, SIMILAR_TO], False),
        ("Indication only",     [INDICATED],                              False),
    ]

    all_results = []
    for name, relations, use_veto in ABLATIONS:
        logging.info(f"Ablation: {name}")
        try:
            summary = cv(
                tf,
                relations=relations,
                use_veto=use_veto,
                k=5,
                models=["ComplEx", "RotatE"],
            )
            summary.columns = ["_".join(col).strip("_") for col in summary.columns]
            summary = summary.reset_index()
            summary.insert(0, "ablation", name)
            all_results.append(summary)
            logging.info(f"\n{summary}")
        except Exception as e:
            logging.warning(f"Ablation '{name}' skipped: {e}")

    if all_results:
        final_results = pd.concat(all_results, ignore_index=True)
        output_path = os.path.join(OUTPUT_DIR, 'ablation_results.csv')
        final_results.to_csv(output_path, index=False)
        logging.info(f"Ablation results saved to {output_path}")


def generate_recommendations(**kwargs):
    import pandas as pd
    from kge.kge_recommender import (
        load_pairs_from_csvs, build_triples_factory,
        train_recommender, recommend_for_drug,
    )
    indicated_pairs, contraindicated_pairs, similar_pairs = load_pairs_from_csvs(
        os.path.join(INPUT_DIR,  'indicated.csv'),
        os.path.join(INPUT_DIR,  'contraindicated.csv'),
        os.path.join(INPUT_DIR, 'similar.csv'),
    )
    tf = build_triples_factory(indicated_pairs, contraindicated_pairs, similar_pairs)

    disease_ids = sorted(set([d for _, d in indicated_pairs] + [d for _, d in contraindicated_pairs]))
    drug_ids    = sorted(set([d for d, _ in indicated_pairs] + [d for d, _ in contraindicated_pairs]))

    rec = train_recommender(tf)

    all_recs = []
    for drug in drug_ids:
        try:
            recs = recommend_for_drug(rec, drug=drug, candidate_diseases=disease_ids, top_k=10)
            recs.insert(0, 'drug', drug)
            all_recs.append(recs)
        except Exception as e:
            logging.warning(f"Skipped {drug}: {e}")

    if all_recs:
        df = pd.concat(all_recs, ignore_index=True)
        df.to_csv(os.path.join(OUTPUT_DIR, 'kge_recommendations.csv'), index=False)
        logging.info(f"Recommendations: {len(df)} rows for {df['drug'].nunique()} drugs")
    else:
        logging.warning("No recommendations generated.")


def validate_kge_outputs(**kwargs):
    import pandas as pd
    for name in ('kge_metrics.csv', 'kge_recommendations.csv', 'ablation_results.csv'):
        path = os.path.join(OUTPUT_DIR, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found at {path}")
        df = pd.read_csv(path)
        logging.info(f"{name}: {len(df)} rows")


# ---------------------------------------------------------------------------
# DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id='pharmalink_pipeline',
    description='Master pipeline: structural similarity → KGE recommendations',
    schedule_interval=None,
    start_date=datetime.now(),
    catchup=False,
    default_args=default_args,
    tags=['pharmalink', 'pipeline', 'master'],
) as dag:

    email_string = Variable.get("notification_email", default_var="admin@example.com")
    notification_emails = [e.strip() for e in email_string.split(',') if e.strip()]

    # -- Similarity stage --
    t1 = PythonOperator(task_id='sim_validate_inputs',   python_callable=validate_similarity_inputs, email=notification_emails)
    t2 = PythonOperator(task_id='sim_compute',           python_callable=compute_similarity,          email=notification_emails)
    t3 = PythonOperator(task_id='sim_validate_output',   python_callable=validate_similarity_output,  email=notification_emails)

    # -- KGE stage --
    t4 = PythonOperator(task_id='kge_validate_inputs',        python_callable=validate_kge_inputs,       email=notification_emails)
    t5 = PythonOperator(task_id='kge_train_and_evaluate',     python_callable=train_and_evaluate,        email=notification_emails, execution_timeout=timedelta(hours=2))
    t6 = PythonOperator(task_id='kge_cross_validate',         python_callable=cross_validate,            email=notification_emails, execution_timeout=timedelta(hours=3))
    t7 = PythonOperator(task_id='kge_generate_recommendations', python_callable=generate_recommendations, email=notification_emails, execution_timeout=timedelta(hours=2))
    t8 = PythonOperator(task_id='kge_validate_outputs',       python_callable=validate_kge_outputs,      email=notification_emails)

    # -- Pipeline order --
    t1 >> t2 >> t3 >> t4 >> [t5, t6] >> t7 >> t8
