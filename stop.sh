#!/bin/bash
sudo docker stop airflow-scheduler airflow-webserver neo4j postgres 2>/dev/null
sudo docker rm   airflow-scheduler airflow-webserver neo4j postgres 2>/dev/null
sudo docker network rm pharmalink-net 2>/dev/null
echo "All stopped."

