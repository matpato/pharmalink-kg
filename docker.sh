#!/usr/bin/env bash
###############################################################################
# docker.sh — Helper script to build and manage the pharmalink-kg stack
###############################################################################
set -euo pipefail

ACTION="${1:-up}"

case "$ACTION" in
  build)
    echo "[pharmalink-kg] Building Docker image (clones MedJsonify)..."
    docker compose build --no-cache
    ;;
  up)
    echo "[pharmalink-kg] Starting all services..."
    docker compose up -d --build
    echo "Waiting for webserver to start..."
    sleep 10
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/jsonify/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/database/output/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/NER/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/input/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/output/ || true
    echo ""
    echo "  Airflow UI  → http://localhost:8081  (admin / admin)"
    echo "  Neo4j UI    → http://localhost:7475  (neo4j / testpassword)"
    echo "  Neo4j Bolt  → bolt://localhost:7688"
    ;;
  down)
    echo "[pharmalink-kg] Stopping all services..."
    docker compose down
    ;;
  logs)
    docker compose logs -f airflow-scheduler airflow-webserver
    ;;
  restart)
    docker compose down
    docker compose up -d --build
    ;;
  permissions)
    echo "[pharmalink-kg] Fixing permissions on mounted directories..."
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/jsonify/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/database/output/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/dags/NER/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/input/ || true
    docker exec -u root airflow-webserver chmod -R 777 /opt/airflow/output/ || true
    echo "Done."
    ;;
  clean)
    echo "[pharmalink-kg] Removing containers, volumes and images..."
    docker compose down -v --rmi local
    ;;
  *)
    echo "Usage: $0 {build|up|down|logs|restart|clean|permissions}"
    exit 1
    ;;
esac


# ---
# bash docker.sh up          # start everything + fix permissions
# bash docker.sh down        # stop everything
# bash docker.sh restart     # restart everything
# bash docker.sh logs        # tail logs
# bash docker.sh clean       # remove everything including volumes
# bash docker.sh permissions # fix permissions manually if needed
# bash docker.sh build       # rebuild image only
