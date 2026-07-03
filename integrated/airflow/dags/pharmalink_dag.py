###############################################################################
#                                                                             #
# @file: pharmalink_dag.py                                                    #
# @description: Master DAG that runs the full pharmalink-kg pipeline          #
#               similarity → disease similarity → KGE, in the correct order  #
# @date: June 2026                                                            #
# @version: 2.0                                                               #
#                                                                             #
# Instead of triggering child DAGs (which has timing/state issues), this      #
# master DAG imports and runs all task functions directly, giving full        #
# visibility and reliable sequencing in a single DAG run.                    #
#                                                                             #
# Airflow Variables:                                                          #
#   notification_email          : comma-separated email list                  #
#   kge_benchmark               : "true" to run Hetionet benchmark            #
#   kge_model                   : KGE model name (default: ComplEx)           #
#   kge_embedding_dim           : embedding dimension (default: 64)           #
#   kge_num_epochs              : training epochs (default: 200)              #
#   kge_cv_k                    : CV folds (default: 5)                       #
#   kge_top_k                   : recommendations per drug (default: 10)      #
#   disease_similarity_threshold: Jaccard threshold (default: 0.5)            #
#   disease_obo_file            : path to cached doid.obo (default: download) #
#   disease_obo_url             : DO OBO URL (default: GitHub raw)            #
#                                                                             #
###############################################################################

from datetime import datetime, timedelta
import logging
import os
from pathlib import Path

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

INPUT_DIR  = '/opt/airflow/input'   # indicated.csv + contraindicated.csv (from MedJsonify)
OUTPUT_DIR = '/opt/airflow/output'  # similar.csv, disease_similar.csv, kge outputs


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _load_graph():
    """Load all CSVs and build the knowledge graph. Shared by all KGE tasks."""
    from kge.kge_recommender import load_pairs_from_csvs, build_triples_factory

    indicated_pairs, contraindicated_pairs, similar_pairs, disease_similar_pairs = \
        load_pairs_from_csvs(
            indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
            contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
            similar_csv=os.path.join(OUTPUT_DIR, 'similar.csv'),
            disease_similar_csv=os.path.join(OUTPUT_DIR, 'disease_similar.csv'),
        )

    tf = build_triples_factory(
        indicated_pairs, contraindicated_pairs,
        similar_pairs, disease_similar_pairs,
    )

    disease_ids = sorted(set(
        [d for _, d in indicated_pairs] + [d for _, d in contraindicated_pairs]
    ))
    drug_ids = sorted(set(
        [d for d, _ in indicated_pairs] + [d for d, _ in contraindicated_pairs]
    ))

    return tf, drug_ids, disease_ids


# ---------------------------------------------------------------------------
# Stage 0: Hetionet benchmark (optional)
# ---------------------------------------------------------------------------

def build_hetionet_csvs(**kwargs):
    """
    Download and reshape Hetionet CSVs into the pipeline format.
    Only runs when kge_benchmark = true.
    """
    import pandas as pd

    input_dir  = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    logging.info("Benchmark mode: reshaping Hetionet CSVs...")

    pd.read_csv(input_dir / "hetionet_indicated.csv",
                header=None, names=["drugs","disease"])\
      .assign(relation="is_indicated")\
      .to_csv(input_dir / "indicated.csv", index=False)

    pd.read_csv(input_dir / "hetionet_contraindicated.csv",
                header=None, names=["drugs","disease"])\
      .assign(relation="is_contraindicated")\
      .to_csv(input_dir / "contraindicated.csv", index=False)

    pd.read_csv(input_dir / "hetionet_compound_sim.csv",
                header=None, names=["drugsA","drugsB"])\
      .assign(tanimoto=0.0, morgan=0.0)\
      .to_csv(output_dir / "similar.csv", index=False)

    pd.read_csv(input_dir / "hetionet_disease_sim.csv",
                header=None, names=["drugsA","drugsB"])\
      .to_csv(output_dir / "disease_similar.csv", index=False)

    logging.info("Hetionet CSVs reshaped and ready.")


# ---------------------------------------------------------------------------
# Stage 1: Structural similarity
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


def compute_structural_similarity(**kwargs):
    from similarities.structural_similarity import compute_similar_csv

    result = compute_similar_csv(
        indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
        contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
        output_path=os.path.join(OUTPUT_DIR, 'similar.csv'),
    )
    logging.info(f"Structural similarity done: {len(result)} pairs written.")


def validate_structural_similarity_output(**kwargs):
    import pandas as pd
    path = os.path.join(OUTPUT_DIR, 'similar.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"similar.csv not found at {path}")
    df = pd.read_csv(path)
    logging.info(f"similar.csv: {len(df)} rows — {list(df.columns)}")
    if df.empty:
        logging.warning("similar.csv is empty — no similar drug pairs found.")


# ---------------------------------------------------------------------------
# Stage 2: Disease similarity
# ---------------------------------------------------------------------------

def validate_disease_similarity_inputs(**kwargs):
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
    logging.info("Disease similarity inputs validated.")


def compute_disease_similarity(**kwargs):
    from similarities.disease_similarity import (
        load_disease_ids, load_obo,
        build_ancestor_sets, compute_similarity, write_output,
    )

    threshold = float(Variable.get("disease_similarity_threshold", default_var="0.5"))
    obo_file  = Variable.get("disease_obo_file", default_var="")
    obo_url   = Variable.get(
        "disease_obo_url",
        default_var=(
            "https://raw.githubusercontent.com/DiseaseOntology/"
            "HumanDiseaseOntology/main/src/ontology/doid.obo"
        )
    )

    indicated_csv       = os.path.join(INPUT_DIR, 'indicated.csv')
    contraindicated_csv = os.path.join(INPUT_DIR, 'contraindicated.csv')
    output_dir          = Path(OUTPUT_DIR)

    disease_ids             = load_disease_ids(indicated_csv, contraindicated_csv)
    onto                    = load_obo(obo_file or None, obo_url)
    ancestor_sets, orig_fmt = build_ancestor_sets(onto, disease_ids)

    if len(ancestor_sets) < 2:
        logging.warning(
            "Fewer than 2 diseases matched in the Disease Ontology. "
            "An empty disease_similar.csv will be written."
        )
        write_output([], output_dir)
        return

    pairs = compute_similarity(ancestor_sets, threshold, orig_fmt)
    write_output(pairs, output_dir)
    logging.info(f"Disease similarity done: {len(pairs)//2} pairs written.")


def validate_disease_similarity_output(**kwargs):
    import pandas as pd
    path = os.path.join(OUTPUT_DIR, 'disease_similar.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"disease_similar.csv not found at {path}")
    df = pd.read_csv(path, header=None, names=["diseaseA", "diseaseB"])
    logging.info(f"disease_similar.csv: {len(df)} rows")
    if df.empty:
        logging.warning(
            "disease_similar.csv is empty — try lowering disease_similarity_threshold."
        )


# ---------------------------------------------------------------------------
# Stage 3: KGE
# ---------------------------------------------------------------------------

def validate_kge_inputs(**kwargs):
    required = [
        os.path.join(INPUT_DIR,  'indicated.csv'),
        os.path.join(INPUT_DIR,  'contraindicated.csv'),
        os.path.join(OUTPUT_DIR, 'similar.csv'),
        os.path.join(OUTPUT_DIR, 'disease_similar.csv'),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Required KGE input files not found: {missing}")
    logging.info("KGE inputs validated.")


def train_and_evaluate(**kwargs):
    from kge.kge_recommender import train_recommender, evaluate_per_relation

    model_name    = Variable.get("kge_model",          default_var="ComplEx")
    embedding_dim = int(Variable.get("kge_embedding_dim", default_var="64"))
    num_epochs    = int(Variable.get("kge_num_epochs",    default_var="200"))

    tf, drug_ids, disease_ids = _load_graph()
    logging.info(f"Graph: {tf.num_entities} entities, {tf.num_triples} triples")

    rec = train_recommender(tf, model_name=model_name,
                            embedding_dim=embedding_dim, num_epochs=num_epochs)
    metrics_df = evaluate_per_relation(rec, disease_ids=disease_ids)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'kge_metrics.csv'), index=False)
    logging.info(f"Metrics:\n{metrics_df.to_string(index=False)}")


def cross_validate_full(**kwargs):
    """Full ablation study — primary dataset only."""
    from kge.kge_recommender import (
        cross_validate as cv,
        INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO,
    )
    import pandas as pd

    embedding_dim = int(Variable.get("kge_embedding_dim", default_var="64"))
    num_epochs    = int(Variable.get("kge_num_epochs",    default_var="200"))
    cv_k          = int(Variable.get("kge_cv_k",          default_var="5"))

    tf, drug_ids, disease_ids = _load_graph()

    ABLATIONS = [
        ("Full model",            [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO], True),
        ("No drug similarity",    [INDICATED, CONTRAINDICATED, DISEASE_SIMILAR_TO],             True),
        ("No disease similarity", [INDICATED, CONTRAINDICATED, SIMILAR_TO],                     True),
        ("No contraindication",   [INDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO],                  False),
        ("No veto",               [INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO], False),
        ("Indication only",       [INDICATED],                                                  False),
    ]

    ablation_path = Path(OUTPUT_DIR) / "ablation_results.csv"
    for name, relations, use_veto in ABLATIONS:
        logging.info(f"Ablation: {name}")
        try:
            summary = cv(
                tf,
                relations=relations,
                use_veto=use_veto,
                k=cv_k,
                models=["ComplEx", "RotatE"],
                embedding_dim=embedding_dim,
                num_epochs=num_epochs,
                disease_ids=disease_ids,
                output_dir=Path(OUTPUT_DIR),
                benchmark=False,
            )
            cv_flat = summary.copy()
            cv_flat.columns = ["_".join(col).strip("_") for col in cv_flat.columns]
            cv_flat = cv_flat.reset_index()
            cv_flat.insert(0, "ablation", name)
            if ablation_path.exists():
                existing = pd.read_csv(ablation_path)
                pd.concat([existing, cv_flat], ignore_index=True)\
                  .to_csv(ablation_path, index=False)
            else:
                cv_flat.to_csv(ablation_path, index=False)
            logging.info(f"Ablation '{name}' saved. \n{summary}")
        except Exception as e:
            logging.warning(f"Ablation '{name}' skipped: {e}")


def cross_validate_benchmark(**kwargs):
    """Full model CV only — Hetionet benchmark."""
    from kge.kge_recommender import (
        cross_validate as cv,
        INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO,
    )

    embedding_dim = int(Variable.get("kge_embedding_dim", default_var="64"))
    num_epochs    = int(Variable.get("kge_num_epochs",    default_var="200"))
    cv_k          = int(Variable.get("kge_cv_k",          default_var="5"))

    tf, drug_ids, disease_ids = _load_graph()

    summary = cv(
        tf,
        relations=[INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO],
        use_veto=True,
        k=cv_k,
        models=["ComplEx", "RotatE"],
        embedding_dim=embedding_dim,
        num_epochs=num_epochs,
        disease_ids=disease_ids,
        output_dir=Path(OUTPUT_DIR),
        benchmark=True,
    )

    benchmark_path = Path(OUTPUT_DIR) / "benchmark_results.csv"
    cv_flat = summary.copy()
    cv_flat.columns = ["_".join(col).strip("_") for col in cv_flat.columns]
    cv_flat = cv_flat.reset_index()
    cv_flat.insert(0, "ablation", "Full model")
    cv_flat.to_csv(benchmark_path, index=False)
    logging.info(f"Benchmark results saved to {benchmark_path}\n{summary}")


def generate_recommendations(**kwargs):
    import pandas as pd
    from kge.kge_recommender import train_recommender, recommend_for_drug

    model_name    = Variable.get("kge_model",          default_var="ComplEx")
    embedding_dim = int(Variable.get("kge_embedding_dim", default_var="64"))
    num_epochs    = int(Variable.get("kge_num_epochs",    default_var="200"))
    top_k         = int(Variable.get("kge_top_k",         default_var="10"))

    tf, drug_ids, disease_ids = _load_graph()
    rec = train_recommender(tf, model_name=model_name,
                            embedding_dim=embedding_dim, num_epochs=num_epochs)

    all_recs = []
    for drug in drug_ids:
        try:
            recs = recommend_for_drug(rec, drug=drug,
                                      candidate_diseases=disease_ids, top_k=top_k)
            recs["drug"] = drug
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
    benchmark = Variable.get("kge_benchmark", default_var="false").lower() == "true"

    outputs = [
        'kge_metrics.csv',
        'benchmark_results.csv' if benchmark else 'ablation_results.csv',
        'kge_recommendations.csv',
    ]
    for name in outputs:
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
    description='Master pipeline: structural similarity → disease similarity → KGE',
    schedule_interval=None,
    start_date=datetime.now(),
    catchup=False,
    default_args=default_args,
    tags=['pharmalink', 'pipeline', 'master'],
) as dag:

    email_string = Variable.get("notification_email", default_var="admin@example.com")
    notification_emails = [e.strip() for e in email_string.split(',') if e.strip()]
    BENCHMARK = Variable.get("kge_benchmark", default_var="false").lower() == "true"

    # -- Stage 0: Hetionet benchmark setup (benchmark mode only) --
    if BENCHMARK:
        t0 = PythonOperator(
            task_id='build_hetionet_csvs',
            python_callable=build_hetionet_csvs,
            email=notification_emails,
        )

    # -- Stage 1: Structural similarity --
    t1 = PythonOperator(task_id='sim_validate_inputs',
                        python_callable=validate_similarity_inputs,
                        email=notification_emails)
    t2 = PythonOperator(task_id='sim_compute_structural',
                        python_callable=compute_structural_similarity,
                        email=notification_emails,
                        execution_timeout=timedelta(hours=2))
    t3 = PythonOperator(task_id='sim_validate_output',
                        python_callable=validate_structural_similarity_output,
                        email=notification_emails)

    # -- Stage 2: Disease similarity --
    t4 = PythonOperator(task_id='dsim_validate_inputs',
                        python_callable=validate_disease_similarity_inputs,
                        email=notification_emails)
    t5 = PythonOperator(task_id='dsim_compute',
                        python_callable=compute_disease_similarity,
                        email=notification_emails,
                        execution_timeout=timedelta(hours=1))
    t6 = PythonOperator(task_id='dsim_validate_output',
                        python_callable=validate_disease_similarity_output,
                        email=notification_emails)

    # -- Stage 3: KGE --
    t7  = PythonOperator(task_id='kge_validate_inputs',
                         python_callable=validate_kge_inputs,
                         email=notification_emails)
    t8  = PythonOperator(task_id='kge_train_and_evaluate',
                         python_callable=train_and_evaluate,
                         email=notification_emails,
                         execution_timeout=timedelta(hours=2))
    t9  = PythonOperator(
            task_id='kge_cross_validate',
            python_callable=cross_validate_benchmark if BENCHMARK else cross_validate_full,
            email=notification_emails,
            execution_timeout=timedelta(hours=3 if BENCHMARK else 6))
    t10 = PythonOperator(task_id='kge_generate_recommendations',
                         python_callable=generate_recommendations,
                         email=notification_emails,
                         execution_timeout=timedelta(hours=2))
    t11 = PythonOperator(task_id='kge_validate_outputs',
                         python_callable=validate_kge_outputs,
                         email=notification_emails)

    # -- Pipeline order --
    if BENCHMARK:
        # benchmark: download hetionet → skip similarity stages → KGE
        t0 >> t7 >> [t8, t9] >> t10 >> t11
    else:
        # primary: validate → structural sim → disease sim → KGE
        t1 >> t2 >> t3 >> t4 >> t5 >> t6 >> t7 >> [t8, t9] >> t10 >> t11