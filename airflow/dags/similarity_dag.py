###############################################################################
#                                                                             #
# @file: similarity_dag.py                                                    #
# @description: Airflow DAG for structural similarity computation             #
# @date: June 2026                                                            #
# @version: 1.0                                                               #
#                                                                             #
# Reads indicated.csv and contraindicated.csv from the database output        #
# directory, fetches SMILES from ChEBI, computes pairwise Tanimoto + Morgan   #
# similarity via RDKit, and writes similar.csv.                               #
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
# Paths — must match the volume mounts in docker-compose.yml
# ---------------------------------------------------------------------------

INPUT_DIR  = '/opt/airflow/input'   # indicated.csv + contraindicated.csv (from MedJsonify)
OUTPUT_DIR = '/opt/airflow/output'  # similar.csv (written by this DAG)


# ---------------------------------------------------------------------------
# Task functions
# ---------------------------------------------------------------------------

def validate_inputs_task(**kwargs):
    """Check that indicated.csv and contraindicated.csv exist before running."""
    required = [
        os.path.join(INPUT_DIR, 'indicated.csv'),
        os.path.join(INPUT_DIR, 'contraindicated.csv'),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Required input files not found: {missing}\n"
            f"Run the MedJsonify pipeline first (medjsonify → graph_export_dag)."
        )
    logging.info("Input files validated.")
    for p in required:
        logging.info(f"  {p}")


def compute_similarity_task(**kwargs):
    """
    Compute pairwise structural similarity between CHEBI drugs and write similar.csv.
    """
    from similarities.structural_similarity import compute_similar_csv

    indicated_csv       = os.path.join(INPUT_DIR,  'indicated.csv')
    contraindicated_csv = os.path.join(INPUT_DIR,  'contraindicated.csv')
    output_path         = os.path.join(OUTPUT_DIR, 'similar.csv')

    logging.info("Starting structural similarity computation...")
    logging.info(f"  indicated_csv:       {indicated_csv}")
    logging.info(f"  contraindicated_csv: {contraindicated_csv}")
    logging.info(f"  output_path:         {output_path}")

    result = compute_similar_csv(
        indicated_csv=indicated_csv,
        contraindicated_csv=contraindicated_csv,
        output_path=output_path,
    )

    logging.info(f"Similarity done: {len(result)} pairs written to {output_path}")
    return len(result)


def validate_output_task(**kwargs):
    """Check that similar.csv was created and is non-empty."""
    output_path = os.path.join(OUTPUT_DIR, 'similar.csv')
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"similar.csv not found at {output_path}")

    import pandas as pd
    df = pd.read_csv(output_path)
    logging.info(f"similar.csv: {len(df)} rows, columns: {list(df.columns)}")

    if df.empty:
        logging.warning("similar.csv is empty — no similar drug pairs found.")
    else:
        logging.info(f"Sample output:\n{df.head(5).to_string(index=False)}")


# ---------------------------------------------------------------------------
# DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id='5_similarity_dag',
    description='Compute pairwise structural similarity between CHEBI drugs',
    schedule_interval=None,          # triggered manually or by upstream DAG
    start_date=datetime.now(),
    catchup=False,
    default_args=default_args,
    tags=['pharmalink', 'similarity', 'rdkit', 'chebi'],
) as dag:

    email_string = Variable.get("notification_email", default_var="admin@example.com")
    notification_emails = [e.strip() for e in email_string.split(',') if e.strip()]

    validate_inputs = PythonOperator(
        task_id='validate_inputs',
        python_callable=validate_inputs_task,
        email=notification_emails,
    )

    compute_similarity = PythonOperator(
        task_id='compute_structural_similarity',
        python_callable=compute_similarity_task,
        email=notification_emails,
    )

    validate_output = PythonOperator(
        task_id='validate_output',
        python_callable=validate_output_task,
        email=notification_emails,
    )

    validate_inputs >> compute_similarity >> validate_output
