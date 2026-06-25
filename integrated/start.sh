#!/bin/bash
set -e

# -----------------------------------------------------------------------
# 0. Absolute paths -- define FIRST before anything else uses them
# -----------------------------------------------------------------------
PHARMALINK=$(pwd)
MEDJSONIFY=$(realpath ../MedJsonify 2>/dev/null || echo "$(dirname $PHARMALINK)/MedJsonify")

echo "Using PHARMALINK=$PHARMALINK"
echo "Using MEDJSONIFY=$MEDJSONIFY"

# -----------------------------------------------------------------------
# 1. Build the image first -- MedJsonify is cloned INSIDE the Dockerfile
# -----------------------------------------------------------------------
if ! sudo docker image inspect pharmalink-kg:latest &>/dev/null; then
  echo "Building pharmalink-kg image..."
  sudo docker build \
    --build-arg MEDJSONIFY_REPO=https://github.com/matpato/MedJsonify.git \
    --build-arg MEDJSONIFY_BRANCH=main \
    -t pharmalink-kg:latest .
else
  echo "Image pharmalink-kg:latest already exists -- skipping build"
fi

# -----------------------------------------------------------------------
# 2. Clone MedJsonify via container if not already on host
# -----------------------------------------------------------------------
if [ ! -d "$MEDJSONIFY" ]; then
  echo "Cloning MedJsonify via container (no direct git access)..."
  sudo docker run --name tmp-clone pharmalink-kg:latest \
    bash -c "git clone --depth 1 https://github.com/matpato/MedJsonify.git /tmp/MedJsonify \
    && tar -czf /tmp/medjsonify.tar.gz -C /tmp MedJsonify"
  sudo docker cp tmp-clone:/tmp/medjsonify.tar.gz ./medjsonify.tar.gz
  sudo docker rm tmp-clone
  sudo tar -xzf ./medjsonify.tar.gz -C ../        # sudo -- root-owned files
  sudo chown -R $USER:$USER "$MEDJSONIFY"         # give ownership back to you
  rm ./medjsonify.tar.gz                          # clean up
  echo "MedJsonify extracted to $MEDJSONIFY"
else
  echo "MedJsonify already present at $MEDJSONIFY"
fi

# Sanity check
if [ ! -f "$MEDJSONIFY/airflow/dags/medjsonify_dag.py" ]; then
  echo "ERROR: DAG files not found in $MEDJSONIFY/airflow/dags/ -- clone may have failed"
  exit 1
fi

MEDJSONIFY_DAGS=$MEDJSONIFY/airflow/dags

# -----------------------------------------------------------------------
# 3. Common env vars
# -----------------------------------------------------------------------
AIRFLOW_ENV=(
  -e AIRFLOW__CORE__EXECUTOR=LocalExecutor
  -e AIRFLOW__CORE__FERNET_KEY=4AqbpqSvD6FYqOJGftMw3seq45BSprdTlaHVhrvvew8=
  -e AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://airflow:airflow@postgres/airflow
  -e AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=false
  -e AIRFLOW__CORE__LOAD_EXAMPLES=false
  -e AIRFLOW__WEBSERVER__EXPOSE_CONFIG=true
  -e AIRFLOW__SMTP__SMTP_HOST=smtp.example.com
  -e AIRFLOW__SMTP__SMTP_USER=admin@example.com
  -e AIRFLOW__SMTP__SMTP_PASSWORD=
  -e AIRFLOW__SMTP__SMTP_PORT=587
  -e AIRFLOW__SMTP__SMTP_MAIL_FROM=admin@example.com
  -e PYTHONPATH=/opt/airflow/dags
  -e AIRFLOW__SCHEDULER__DAG_DIR_LIST_INTERVAL=120
  -e AIRFLOW__SCHEDULER__MIN_FILE_PROCESS_INTERVAL=60
  -e AIRFLOW__WEBSERVER__WORKERS=2
)

# -----------------------------------------------------------------------
# 4. Common volumes -- now all paths exist on the host
# -----------------------------------------------------------------------
AIRFLOW_VOLS=(
  -v airflow-logs:/opt/airflow/logs

  # MedJsonify DAGs
  -v $MEDJSONIFY_DAGS/medjsonify_dag.py:/opt/airflow/dags/medjsonify_dag.py:ro
  -v $MEDJSONIFY_DAGS/converter_dag.py:/opt/airflow/dags/converter_dag.py:ro
  -v $MEDJSONIFY_DAGS/ner_dag.py:/opt/airflow/dags/ner_dag.py:ro
  -v $MEDJSONIFY_DAGS/neo4j_dag.py:/opt/airflow/dags/neo4j_dag.py:ro
  -v $MEDJSONIFY_DAGS/graph_export_dag.py:/opt/airflow/dags/graph_export_dag.py:ro
  -v $MEDJSONIFY_DAGS/data_acquisition_dag.py:/opt/airflow/dags/data_acquisition_dag.py:ro
  -v $MEDJSONIFY_DAGS/utils:/opt/airflow/dags/utils:ro

  # pharmalink-kg DAGs
  -v $PHARMALINK/airflow/dags/similarity_dag.py:/opt/airflow/dags/similarity_dag.py:ro
  -v $PHARMALINK/airflow/dags/kge_dag.py:/opt/airflow/dags/kge_dag.py:ro
  -v $PHARMALINK/airflow/dags/pharmalink_dag.py:/opt/airflow/dags/pharmalink_dag.py:ro

  # MedJsonify output -> both input paths point to same host directory
  -v $MEDJSONIFY/04_database/output:/opt/airflow/input
  -v $MEDJSONIFY/04_database/output:/opt/airflow/dags/database/output

  # MedJsonify config files
  -v $MEDJSONIFY/01_upload/upload.ini:/opt/airflow/dags/upload/upload.ini
  -v $MEDJSONIFY/04_database/neo4j.ini:/opt/airflow/dags/database/neo4j.ini

  # pharmalink-kg output
  -v $PHARMALINK/output:/opt/airflow/output

  # pharmalink-kg modules
  -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities
  -v $PHARMALINK/02_kge:/opt/airflow/dags/kge
)

# -----------------------------------------------------------------------
# 5. Infrastructure
# -----------------------------------------------------------------------
echo "Creating network and volumes..."
sudo docker network create pharmalink-net 2>/dev/null || true
sudo docker volume create postgres-data
sudo docker volume create neo4j-data
sudo docker volume create neo4j-logs
sudo docker volume create airflow-logs

echo "Starting Postgres..."
sudo docker run -d --name postgres \
  --network pharmalink-net \
  -e POSTGRES_USER=airflow \
  -e POSTGRES_PASSWORD=airflow \
  -e POSTGRES_DB=airflow \
  -v postgres-data:/var/lib/postgresql/data \
  postgres:15

echo "Waiting for Postgres..."
until sudo docker exec postgres \
  pg_isready -U airflow 2>/dev/null; do
  echo "  still waiting..."
  sleep 3
done

echo "Starting Neo4j..."
sudo docker run -d --name neo4j \
  --hostname medjsonify_neo4j \
  --network pharmalink-net \
  --network-alias medjsonify_neo4j \
  -e NEO4J_AUTH=neo4j/testpassword \
  -e 'NEO4J_PLUGINS=["apoc"]' \
  -e NEO4J_dbms_security_procedures_unrestricted=apoc.* \
  -e NEO4J_server_memory_heap_initial__size=512m \
  -e NEO4J_server_memory_heap_max__size=2g \
  -e NEO4J_server_memory_pagecache_size=512m \
  -p 7475:7474 \
  -p 7688:7687 \
  -v neo4j-data:/data \
  -v neo4j-logs:/logs \
  neo4j:5.18

# -----------------------------------------------------------------------
# 6. Airflow init (runs once then exits)
# -----------------------------------------------------------------------
echo "Running airflow-init..."
sudo docker run --rm --name airflow-init \
  --network pharmalink-net \
  "${AIRFLOW_ENV[@]}" \
  "${AIRFLOW_VOLS[@]}" \
  pharmalink-kg:latest bash -c "
    airflow db migrate && \
    airflow users create \
      --username admin \
      --firstname Admin \
      --lastname User \
      --role Admin \
      --email admin@example.com \
      --password admin && \
    airflow variables set notification_email admin@example.com
  "

# -----------------------------------------------------------------------
# 6b. Pre-convert CSV files to UTF-8 (fixes jsonifyer encoding issue)
# -----------------------------------------------------------------------
echo "Pre-converting CSV files to UTF-8..."
sudo docker run --rm \
  -v $MEDJSONIFY/02_jsonify:/opt/airflow/dags/jsonify \
  pharmalink-kg:latest bash -c "
python3 -c \"
import pandas as pd
import os

csv_dir = '/opt/airflow/dags/jsonify/input/csv_files'

if not os.path.exists(csv_dir):
    print('WARNING: CSV directory not found -- skipping conversion')
    exit(0)

files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
if not files:
    print('WARNING: No CSV files found -- skipping conversion')
    exit(0)

for filename in files:
    path = os.path.join(csv_dir, filename)
    converted = False
    for encoding in ['utf-8', 'windows-1252', 'latin-1', 'iso-8859-1']:
        try:
            df = pd.read_csv(path, encoding=encoding, skiprows=3, low_memory=False)
            if encoding != 'utf-8':
                df.to_csv(path, encoding='utf-8', index=False)
                print(f'Converted ({encoding} -> utf-8): {filename}')
            else:
                print(f'Already utf-8: {filename}')
            converted = True
            break
        except (UnicodeDecodeError, Exception):
            continue
    if not converted:
        print(f'FAILED to convert: {filename} -- skipping')
\"
"
echo "CSV pre-conversion done."  

# -----------------------------------------------------------------------
# 7. Airflow webserver
# -----------------------------------------------------------------------
echo "Starting Airflow webserver..."
sudo docker run -d --name airflow-webserver \
  --network pharmalink-net \
  "${AIRFLOW_ENV[@]}" \
  "${AIRFLOW_VOLS[@]}" \
  -p 8081:8080 \
  pharmalink-kg:latest webserver

# -----------------------------------------------------------------------
# 8. Airflow scheduler
# -----------------------------------------------------------------------
echo "Starting Airflow scheduler..."
sudo docker run -d --name airflow-scheduler \
  --network pharmalink-net \
  "${AIRFLOW_ENV[@]}" \
  "${AIRFLOW_VOLS[@]}" \
  pharmalink-kg:latest scheduler

# -----------------------------------------------------------------------
# 9. Fix permissions on mounted directories
# -----------------------------------------------------------------------

echo "Syncing MedJsonify output to KGE input..."
sudo docker exec airflow-webserver cp /opt/airflow/input/indicated.csv /opt/airflow/dags/database/output/indicated.csv
sudo docker exec airflow-webserver cp /opt/airflow/input/contraindicated.csv /opt/airflow/dags/database/output/contraindicated.csv
echo "Sync done."

# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------
echo ""
echo "All services running:"
sudo docker ps
echo ""
echo "  Airflow UI  -> http://localhost:8081  (admin / admin)"
echo "  Neo4j UI    -> http://localhost:7475  (neo4j / testpassword)"