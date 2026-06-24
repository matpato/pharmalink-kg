###############################################################################
#                                                                             #
# @file: Dockerfile                                                           #
# @description: Docker image for pharmalink-kg pipeline                      #
#               Clones MedJsonify and integrates it into the Airflow DAG     #
#               structure expected by pharmalink-kg.                         #
#                                                                             #
# MedJsonify real structure:                                                  #
#   01_upload/   → importable as "upload"                                    #
#   02_jsonify/  → importable as "jsonify"                                   #
#   03_NER/      → importable as "NER"                                       #
#   04_database/ → importable as "database"                                  #
#   airflow/     → excluded (pharmalink-kg has its own DAGs)                 #
#                                                                             #
###############################################################################

FROM apache/airflow:2.9.1-python3.11

ARG MEDJSONIFY_REPO=https://github.com/matpato/MedJsonify.git
ARG MEDJSONIFY_BRANCH=main

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        openjdk-17-jre-headless \
        curl \
        wget \
        gawk \
        grep \
        sed \
        bash \
        coreutils \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# ---------------------------------------------------------------------------
# Clone MedJsonify and place each module under its expected import name.
# The airflow/ subfolder is intentionally excluded to avoid DAG conflicts.
# ---------------------------------------------------------------------------
RUN git clone --depth 1 --branch ${MEDJSONIFY_BRANCH} ${MEDJSONIFY_REPO} /tmp/MedJsonify \
    && cp -r /tmp/MedJsonify/01_upload   /opt/airflow/dags/upload   \
    && cp -r /tmp/MedJsonify/02_jsonify  /opt/airflow/dags/jsonify  \
    && cp -r /tmp/MedJsonify/03_NER      /opt/airflow/dags/NER      \
    && cp -r /tmp/MedJsonify/04_database /opt/airflow/dags/database \
    && rm -rf /tmp/MedJsonify

# Make ontology shell scripts executable
RUN find /opt/airflow/dags/NER/ontologies/scripts -name "*.sh" \
        -exec chmod +x {} + 2>/dev/null || true

# ---------------------------------------------------------------------------
# .airflowignore — tell Airflow to only scan for DAGs at the top level.
# All subdirectories (NER/, upload/, jsonify/, database/, etc.) are Python
# modules, not DAG folders, and must not be parsed by the DAG loader.
# ---------------------------------------------------------------------------
RUN printf 'upload/\njsonify/\nNER/\ndatabase/\nsimilarities/\nkge/\n' \
        > /opt/airflow/dags/.airflowignore

# ---------------------------------------------------------------------------
# Copy pharmalink-kg modules
# ---------------------------------------------------------------------------
COPY 01_similarities/ /opt/airflow/dags/similarities/
COPY 02_kge/          /opt/airflow/dags/kge/

RUN chown -R airflow:root /opt/airflow/dags/

USER airflow

RUN pip install --no-cache-dir --upgrade pip

# ---------------------------------------------------------------------------
# All dependencies (MedJsonify requirements.txt + pharmalink-kg extras)
# Note: apache-airflow is NOT listed here — it's already in the base image
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir \
    # MedJsonify core
    jsonifyer==0.1.10 \
    python-Levenshtein>=0.12.2 \
    fuzzywuzzy[speedup]>=0.18.0 \
    owlready2==0.47 \
    tqdm==4.67.1 \
    # Database
    neo4j==5.28.0 \
    # Data processing
    pandas>=2.0.0 \
    openpyxl>=3.0.0 \
    # Chemistry
    rdkit-pypi \
    # NLP
    nltk>=3.8.0 \
    # Web / parsing
    beautifulsoup4>=4.9.3 \
    lxml>=4.9.0 \
    requests \
    # Airflow providers
    apache-airflow-providers-common-sql \
    apache-airflow-providers-postgres \
    # Retry
    tenacity \
    # KGE (pharmalink-kg)
    pykeen \
    torch

RUN python -c "import nltk; \
    nltk.download('punkt', quiet=True); \
    nltk.download('punkt_tab', quiet=True); \
    nltk.download('stopwords', quiet=True); \
    nltk.download('averaged_perceptron_tagger', quiet=True)"

# ---------------------------------------------------------------------------
# PYTHONPATH — all modules importable from /opt/airflow/dags/
# ---------------------------------------------------------------------------
ENV PYTHONPATH="/opt/airflow/dags:${PYTHONPATH}"

ENV AIRFLOW_HOME=/opt/airflow
WORKDIR /opt/airflow
