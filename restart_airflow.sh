#!/bin/bash
PHARMALINK=$(pwd)
MEDJSONIFY=$(realpath ../MedJsonify 2>/dev/null || echo "$(dirname $PHARMALINK)/MedJsonify")
MEDJSONIFY_DAGS=$MEDJSONIFY/airflow/dags

AIRFLOW_ENV=(
  -e AIRFLOW__CORE__EXECUTOR=LocalExecutor
  -e AIRFLOW__CORE__FERNET_KEY=4AqbpqSvD6FYqOJGftMw3seq45BSprdTlaHVhrvvew8=
  -e AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://airflow:airflow@postgres/airflow
  -e AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=false
  -e AIRFLOW__CORE__LOAD_EXAMPLES=false
  -e AIRFLOW__WEBSERVER__EXPOSE_CONFIG=true
  -e PYTHONPATH=/opt/airflow/dags
  -e AIRFLOW__SCHEDULER__DAG_DIR_LIST_INTERVAL=120
  -e AIRFLOW__SCHEDULER__MIN_FILE_PROCESS_INTERVAL=60
  -e AIRFLOW__WEBSERVER__WORKERS=2
)

AIRFLOW_VOLS=(
  -v airflow-logs:/opt/airflow/logs
  -v $MEDJSONIFY_DAGS/medjsonify_dag.py:/opt/airflow/dags/medjsonify_dag.py:ro
  -v $MEDJSONIFY_DAGS/converter_dag.py:/opt/airflow/dags/converter_dag.py:ro
  -v $MEDJSONIFY_DAGS/ner_dag.py:/opt/airflow/dags/ner_dag.py:ro
  -v $MEDJSONIFY_DAGS/neo4j_dag.py:/opt/airflow/dags/neo4j_dag.py:ro
  -v $MEDJSONIFY_DAGS/graph_export_dag.py:/opt/airflow/dags/graph_export_dag.py:ro
  -v $MEDJSONIFY_DAGS/data_acquisition_dag.py:/opt/airflow/dags/data_acquisition_dag.py:ro
  -v $MEDJSONIFY_DAGS/utils:/opt/airflow/dags/utils:ro
  -v $PHARMALINK/airflow/dags/similarity_dag.py:/opt/airflow/dags/similarity_dag.py:ro
  -v $PHARMALINK/airflow/dags/kge_dag.py:/opt/airflow/dags/kge_dag.py:ro
  -v $PHARMALINK/airflow/dags/pharmalink_dag.py:/opt/airflow/dags/pharmalink_dag.py:ro
  -v $MEDJSONIFY/database/output:/opt/airflow/input
  -v $MEDJSONIFY/upload/upload.ini:/opt/airflow/dags/upload/upload.ini
  -v $MEDJSONIFY/database/neo4j.ini:/opt/airflow/dags/database/neo4j.ini
  -v $PHARMALINK/output:/opt/airflow/output
  -v $PHARMALINK/similarities:/opt/airflow/dags/similarities
  -v $PHARMALINK/kge:/opt/airflow/dags/kge
)

echo "Starting Airflow webserver..."
sudo docker run -d --name airflow-webserver \
  --network pharmalink-net \
  "${AIRFLOW_ENV[@]}" \
  "${AIRFLOW_VOLS[@]}" \
  -p 8081:8080 \
  pharmalink-kg:latest webserver

echo "Starting Airflow scheduler..."
sudo docker run -d --name airflow-scheduler \
  --network pharmalink-net \
  "${AIRFLOW_ENV[@]}" \
  "${AIRFLOW_VOLS[@]}" \
  pharmalink-kg:latest scheduler

echo "Fixing permissions..."
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/jsonify/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/database/output/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/NER/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/input/
sudo docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/output/

echo "Done. Airflow UI -> http://localhost:8081"
