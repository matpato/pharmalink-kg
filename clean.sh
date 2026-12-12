#!/bin/bash
echo "Stopping pharmalink-kg containers..."
sudo docker stop airflow-scheduler airflow-webserver neo4j postgres 2>/dev/null || true

echo "Removing pharmalink-kg containers..."
sudo docker rm airflow-scheduler airflow-webserver neo4j postgres 2>/dev/null || true

echo "Removing pharmalink-kg image..."
sudo docker rmi pharmalink-kg:latest 2>/dev/null || true

echo "Removing pharmalink-kg network..."
sudo docker network rm pharmalink-net 2>/dev/null || true

echo "Removing pharmalink-kg volumes..."
sudo docker volume rm postgres-data neo4j-data neo4j-logs airflow-logs 2>/dev/null || true

echo ""
echo "Verifying:"
sudo docker ps -a
sudo docker images
sudo docker volume ls
sudo docker network ls

echo ""
echo "Done. Run 'bash standalone/run_pharmalink-kg.sh' to start fresh."
