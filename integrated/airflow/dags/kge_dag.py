###############################################################################
#                                                                             #
# @file: kge_dag.py                                                           #
# @description: Airflow DAG for Knowledge Graph Embedding training and        #
#               drug-disease recommendation                                   #
# @date: June 2026                                                            #
# @version: 2.0                                                               #
#                                                                             #
# Reads indicated.csv, contraindicated.csv, similar.csv, and                  #
# disease_similar.csv from the database output directory, trains ComplEx and  #
# RotatE KGE models via PyKEEN, runs k-fold cross-validation with ablation   #
# study, and produces:                                                        #
#   - ablation_results.csv    : MRR / Hits@10 per relation per ablation      #
#   - kge_recommendations.csv : Top-k disease recommendations per drug        #
#                                                                             #
###############################################################################

from datetime import datetime, timedelta
import logging
import os
from pathlib import Path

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
OUTPUT_DIR = '/opt/airflow/output'  # similar.csv + disease_similar.csv (input)
                                    # ablation_results.csv + kge_recommendations.csv (output)
BENCHMARK = Variable.get("kge_benchmark", default_var="false").lower() == "true"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_graph(with_disease_sim: bool = True):
    """
    Load all CSVs and build the knowledge graph.
    Shared by multiple tasks to avoid code duplication.
    """
    from kge.kge_recommender import load_pairs_from_csvs, build_triples_factory

    disease_similar_csv = os.path.join(OUTPUT_DIR, 'disease_similar.csv')

    indicated_pairs, contraindicated_pairs, similar_pairs, disease_similar_pairs = \
        load_pairs_from_csvs(
            indicated_csv=os.path.join(INPUT_DIR,  'indicated.csv'),
            contraindicated_csv=os.path.join(INPUT_DIR,  'contraindicated.csv'),
            similar_csv=os.path.join(OUTPUT_DIR, 'similar.csv'),
            disease_similar_csv=disease_similar_csv if with_disease_sim else None,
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
# Task functions
# ---------------------------------------------------------------------------

def validate_inputs_task(**kwargs):
    """Check that all input CSVs exist before running."""
    required = [
        os.path.join(INPUT_DIR,  'indicated.csv'),
        os.path.join(INPUT_DIR,  'contraindicated.csv'),
        os.path.join(OUTPUT_DIR, 'similar.csv'),
        os.path.join(OUTPUT_DIR, 'disease_similar.csv'),
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Required input files not found: {missing}\n"
            f"Run 5_similarity_dag and 6_disease_similarity_dag first."
        )
    logging.info("Input files validated:")
    for p in required:
        logging.info(f"  {p}")


def load_and_build_graph_task(**kwargs):
    """Load CSVs, build the knowledge graph, and push stats to XCom."""
    tf, drug_ids, disease_ids = _load_graph()

    logging.info(f"Graph built:")
    logging.info(f"  Entities:  {tf.num_entities}")
    logging.info(f"  Relations: {tf.num_relations}")
    logging.info(f"  Triples:   {tf.num_triples}")
    logging.info(f"  Drugs:     {len(drug_ids)}")
    logging.info(f"  Diseases:  {len(disease_ids)}")

    ti = kwargs['ti']
    ti.xcom_push(key='num_entities', value=tf.num_entities)
    ti.xcom_push(key='num_triples',  value=tf.num_triples)
    ti.xcom_push(key='num_drugs',    value=len(drug_ids))
    ti.xcom_push(key='num_diseases', value=len(disease_ids))


def train_and_evaluate_task(**kwargs):
    """Train the KGE model (80/20 split) and save per-relation metrics."""
    from kge.kge_recommender import train_recommender, evaluate_per_relation

    model_name     = Variable.get("kge_model",      default_var="ComplEx")
    embedding_dim  = int(Variable.get("kge_embedding_dim", default_var="64"))
    num_epochs     = int(Variable.get("kge_num_epochs",    default_var="200"))

    tf, drug_ids, disease_ids = _load_graph()

    logging.info(f"Training KGE model ({model_name}, 80/20 split, {num_epochs} epochs)...")
    rec = train_recommender(
        tf,
        model_name=model_name,
        embedding_dim=embedding_dim,
        num_epochs=num_epochs,
    )

    logging.info("Evaluating per-relation metrics...")
    metrics_df = evaluate_per_relation(rec, disease_ids=disease_ids)
    metrics_path = os.path.join(OUTPUT_DIR, 'kge_metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)

    logging.info(f"Metrics saved to {metrics_path}")
    logging.info(f"\n{metrics_df.to_string(index=False)}")


def cross_validate_task(**kwargs):
    """
    Run k-fold cross-validation with ablation study.
    Saves ablation_results.csv incrementally after each ablation.
    """
    from kge.kge_recommender import (
        cross_validate,
        INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO,
    )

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

    import pandas as pd
    ablation_path = Path(OUTPUT_DIR) / "ablation_results.csv"

    for name, relations, use_veto in ABLATIONS:
        logging.info(f"\n--- Ablation: {name} ---")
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
                output_dir=Path(OUTPUT_DIR),
                benchmark=False,
            )

            cv_flat = cv_summary.copy()
            cv_flat.columns = ["_".join(col).strip("_") for col in cv_flat.columns]
            cv_flat = cv_flat.reset_index()
            cv_flat.insert(0, "ablation", name)

            if ablation_path.exists():
                existing = pd.read_csv(ablation_path)
                pd.concat([existing, cv_flat], ignore_index=True)\
                  .to_csv(ablation_path, index=False)
            else:
                cv_flat.to_csv(ablation_path, index=False)

            logging.info(f"Ablation '{name}' saved to {ablation_path}")
            logging.info(f"\n{cv_summary}")

        except Exception as e:
            logging.warning(f"Ablation '{name}' skipped: {e}")

    logging.info(f"Cross-validation complete. Results saved to {ablation_path}")


def build_hetionet_csvs_task(**kwargs):
    """
    Download and reshape Hetionet CSVs into the pipeline format.
    Only runs in benchmark mode.
    """
    import pandas as pd
    from pathlib import Path
    from kge.build_hetionet_csvs import (
        download_bytes, build_id_to_name,
        extract_edges, write_csvs,
    )

    input_dir  = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    logging.info("Benchmark mode: downloading and reshaping Hetionet CSVs...")

    # indicated
    pd.read_csv(input_dir / "hetionet_indicated.csv",
                header=None, names=["drugs","disease"])\
      .assign(relation="is_indicated")\
      .to_csv(input_dir / "indicated.csv", index=False)

    # contraindicated
    pd.read_csv(input_dir / "hetionet_contraindicated.csv",
                header=None, names=["drugs","disease"])\
      .assign(relation="is_contraindicated")\
      .to_csv(input_dir / "contraindicated.csv", index=False)

    # drug-drug similarity
    pd.read_csv(input_dir / "hetionet_compound_sim.csv",
                header=None, names=["drugsA","drugsB"])\
      .assign(tanimoto=0.0, morgan=0.0)\
      .to_csv(output_dir / "similar.csv", index=False)

    # disease-disease similarity
    pd.read_csv(input_dir / "hetionet_disease_sim.csv",
                header=None, names=["drugsA","drugsB"])\
      .to_csv(output_dir / "disease_similar.csv", index=False)

    logging.info("Hetionet CSVs reshaped and ready.")


def cross_validate_benchmark_task(**kwargs):
    """
    Run k-fold CV on the full model only (no ablation study).
    Only runs in benchmark mode.
    """
    from kge.kge_recommender import (
        cross_validate,
        INDICATED, CONTRAINDICATED, SIMILAR_TO, DISEASE_SIMILAR_TO,
    )
    import pandas as pd

    embedding_dim = int(Variable.get("kge_embedding_dim", default_var="64"))
    num_epochs    = int(Variable.get("kge_num_epochs",    default_var="200"))
    cv_k          = int(Variable.get("kge_cv_k",          default_var="5"))

    tf, drug_ids, disease_ids = _load_graph()

    logging.info("Benchmark mode: running full model CV (ComplEx + RotatE)...")
    cv_summary = cross_validate(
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
    cv_flat = cv_summary.copy()
    cv_flat.columns = ["_".join(col).strip("_") for col in cv_flat.columns]
    cv_flat = cv_flat.reset_index()
    cv_flat.insert(0, "ablation", "Full model")
    cv_flat.to_csv(benchmark_path, index=False)

    logging.info(f"Benchmark results saved to {benchmark_path}")
    logging.info(f"\n{cv_summary}")


def generate_recommendations_task(**kwargs):
    """Generate top-k disease recommendations for every drug and save CSV."""
    import pandas as pd
    from kge.kge_recommender import train_recommender, recommend_for_drug

    model_name    = Variable.get("kge_model",         default_var="ComplEx")
    embedding_dim = int(Variable.get("kge_embedding_dim", default_var="64"))
    num_epochs    = int(Variable.get("kge_num_epochs",    default_var="200"))
    top_k         = int(Variable.get("kge_top_k",         default_var="10"))

    tf, drug_ids, disease_ids = _load_graph()

    logging.info(f"Training final model for recommendations "
                 f"({len(drug_ids)} drugs, {len(disease_ids)} diseases)...")
    rec = train_recommender(
        tf,
        model_name=model_name,
        embedding_dim=embedding_dim,
        num_epochs=num_epochs,
    )

    logging.info("Generating recommendations...")
    all_recs = []
    for drug in drug_ids:
        try:
            recs = recommend_for_drug(
                rec,
                drug=drug,
                candidate_diseases=disease_ids,
                top_k=top_k,
            )
            recs["drug"] = drug
            all_recs.append(recs)
        except Exception as e:
            logging.warning(f"Recommendation skipped for {drug}: {e}")

    if all_recs:
        recommendations_df = pd.concat(all_recs, ignore_index=True)
        recs_path = os.path.join(OUTPUT_DIR, 'kge_recommendations.csv')
        recommendations_df.to_csv(recs_path, index=False)
        logging.info(
            f"Recommendations saved to {recs_path} "
            f"({len(recommendations_df)} rows, "
            f"{recommendations_df['drug'].nunique()} drugs)"
        )
        logging.info(f"Sample:\n{recommendations_df.head(10).to_string(index=False)}")
    else:
        logging.warning("No recommendations generated.")


def validate_outputs_task(**kwargs):
    import pandas as pd
    benchmark = Variable.get("kge_benchmark", default_var="false").lower() == "true"

    outputs = {
        'benchmark_results.csv' if benchmark else 'ablation_results.csv':
            os.path.join(OUTPUT_DIR, 'benchmark_results.csv' if benchmark else 'ablation_results.csv'),
        'kge_recommendations.csv':
            os.path.join(OUTPUT_DIR, 'kge_recommendations.csv'),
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
    dag_id='7_kge_dag',
    description='Train KGE model and generate drug-disease recommendations',
    schedule_interval=None,
    start_date=datetime.now(),
    catchup=False,
    default_args=default_args,
    tags=['pharmalink', 'kge', 'pykeen', 'recommendations'],
) as dag:

    email_string = Variable.get("notification_email", default_var="admin@example.com")
    notification_emails = [e.strip() for e in email_string.split(',') if e.strip()]

    BENCHMARK = Variable.get("kge_benchmark", default_var="false").lower() == "true"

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

    cross_validate_op = PythonOperator(
        task_id='cross_validate',
        python_callable=cross_validate_task,
        email=notification_emails,
        execution_timeout=timedelta(hours=6),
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

    if BENCHMARK:
        build_hetionet = PythonOperator(
            task_id='build_hetionet_csvs',
            python_callable=build_hetionet_csvs_task,
            email=notification_emails,
        )
        cv_op = PythonOperator(
            task_id='cross_validate_benchmark',
            python_callable=cross_validate_benchmark_task,
            email=notification_emails,
            execution_timeout=timedelta(hours=3),
        )
        # benchmark pipeline: download -> validate -> build graph -> train+CV -> recommendations -> validate
        build_hetionet >> validate_inputs >> build_graph >> [train_evaluate, cv_op]
        [train_evaluate, cv_op] >> generate_recommendations >> validate_outputs

    else:
        cv_op = PythonOperator(
            task_id='cross_validate',
            python_callable=cross_validate_task,
            email=notification_emails,
            execution_timeout=timedelta(hours=6),
        )
        # primary pipeline: validate -> build graph -> train+CV -> recommendations -> validate
        validate_inputs >> build_graph >> [train_evaluate, cv_op]
        [train_evaluate, cv_op] >> generate_recommendations >> validate_outputs