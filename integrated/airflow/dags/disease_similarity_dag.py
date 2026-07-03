###############################################################################
#                                                                             #
# @file: disease_similarity_dag.py                                            #
# @description: Airflow DAG for disease semantic similarity computation       #
# @date: June 2026                                                            #
# @version: 1.0                                                               #
#                                                                             #
# Reads indicated.csv and contraindicated.csv from the database output        #
# directory, computes pairwise semantic similarity between DOID diseases      #
# using the Disease Ontology (DO) ancestor Jaccard coefficient, and writes    #
# disease_similar.csv.                                                        #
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
OUTPUT_DIR = '/opt/airflow/output'  # disease_similar.csv (written by this DAG)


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
            f"Run the MedJsonify pipeline first (medjsonify -> graph_export_dag)."
        )
    logging.info("Input files validated.")
    for p in required:
        logging.info(f"  {p}")


def compute_similarity_task(**kwargs):
    """
    Compute pairwise semantic similarity between DOID diseases using the
    Disease Ontology ancestor Jaccard coefficient and write disease_similar.csv.
    """
    from similarities.disease_similarity import (
        load_disease_ids,
        load_obo,
        build_ancestor_sets,
        compute_similarity,
        write_output,
    )
    from pathlib import Path

    indicated_csv       = os.path.join(INPUT_DIR,  'indicated.csv')
    contraindicated_csv = os.path.join(INPUT_DIR,  'contraindicated.csv')
    output_dir          = Path(OUTPUT_DIR)

    # configurable via Airflow Variables
    threshold = float(Variable.get("disease_similarity_threshold", default_var="0.5"))
    obo_file  = Variable.get("disease_obo_file",  default_var="")
    obo_url   = Variable.get("disease_obo_url",
                              default_var=(
                                  "https://raw.githubusercontent.com/DiseaseOntology/"
                                  "HumanDiseaseOntology/main/src/ontology/doid.obo"
                              ))

    logging.info("Starting disease semantic similarity computation...")
    logging.info(f"  indicated_csv:       {indicated_csv}")
    logging.info(f"  contraindicated_csv: {contraindicated_csv}")
    logging.info(f"  output_dir:          {output_dir}")
    logging.info(f"  threshold:           {threshold}")
    logging.info(f"  obo_file:            {obo_file or '(download)'}")

    disease_ids             = load_disease_ids(indicated_csv, contraindicated_csv)
    onto                    = load_obo(obo_file or None, obo_url)
    ancestor_sets, orig_fmt = build_ancestor_sets(onto, disease_ids)

    if len(ancestor_sets) < 2:
        logging.warning(
            "Fewer than 2 diseases matched in the Disease Ontology. "
            "An empty disease_similar.csv will be written. "
            "Check that your disease IDs use DOID format (DOID:XXXX or DOID_XXXX)."
        )
        write_output([], output_dir)
        return 0

    pairs = compute_similarity(ancestor_sets, threshold, orig_fmt)
    write_output(pairs, output_dir)

    logging.info(f"Disease similarity done: {len(pairs)//2} pairs written to "
                 f"{output_dir / 'disease_similar.csv'}")
    return len(pairs) // 2


def validate_output_task(**kwargs):
    """Check that disease_similar.csv was created and is non-empty."""
    output_path = os.path.join(OUTPUT_DIR, 'disease_similar.csv')
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"disease_similar.csv not found at {output_path}")

    import pandas as pd
    df = pd.read_csv(output_path, header=None, names=["diseaseA", "diseaseB"])
    logging.info(f"disease_similar.csv: {len(df)} rows")

    if df.empty:
        logging.warning("disease_similar.csv is empty — no similar disease pairs found. "
                        "Try lowering the disease_similarity_threshold Airflow Variable.")
    else:
        logging.info(f"Sample output:\n{df.head(5).to_string(index=False)}")


# ---------------------------------------------------------------------------
# DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id='6_disease_similarity_dag',
    description='Compute pairwise semantic similarity between DOID diseases',
    schedule_interval=None,          # triggered manually or by upstream DAG
    start_date=datetime.now(),
    catchup=False,
    default_args=default_args,
    tags=['pharmalink', 'similarity', 'disease-ontology', 'doid'],
) as dag:

    email_string = Variable.get("notification_email", default_var="admin@example.com")
    notification_emails = [e.strip() for e in email_string.split(',') if e.strip()]

    validate_inputs = PythonOperator(
        task_id='validate_inputs',
        python_callable=validate_inputs_task,
        email=notification_emails,
    )

    compute_similarity = PythonOperator(
        task_id='compute_disease_similarity',
        python_callable=compute_similarity_task,
        email=notification_emails,
    )

    validate_output = PythonOperator(
        task_id='validate_output',
        python_callable=validate_output_task,
        email=notification_emails,
    )

    validate_inputs >> compute_similarity >> validate_output