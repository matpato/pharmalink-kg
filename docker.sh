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
  clean)
    echo "[pharmalink-kg] Removing containers, volumes and images..."
    docker compose down -v --rmi local
    ;;
  *)
    echo "Usage: $0 {build|up|down|logs|restart|clean}"
    exit 1
    ;;
esac
