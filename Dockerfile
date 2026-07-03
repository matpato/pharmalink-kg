###############################################################################
#                                                                             #
# @file: Dockerfile                                                           #
# @description: Docker image for pharmalink-kg pipeline                      #
#               Clones MedJsonify and integrates it into the Airflow DAG     #
#               structure expected by pharmalink-kg.                         #
###############################################################################

FROM nvidia/cuda:11.4.3-cudnn8-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV AIRFLOW_VERSION=2.9.1
ENV AIRFLOW_HOME=/opt/airflow
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"
ENV PYTHONPATH="/opt/airflow/dags:${PYTHONPATH:-}"

ARG MEDJSONIFY_REPO=https://github.com/matpato/MedJsonify.git
ARG MEDJSONIFY_BRANCH=main

# -----------------------------------------------------------------------
# System packages
# -----------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3.11-distutils \
        git \
        wget \
        gawk \
        grep \
        sed \
        bash \
        coreutils \
        openjdk-17-jre-headless \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

RUN ln -sf /usr/bin/python3.11 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.11 /usr/bin/python && \
    ln -sf /usr/local/bin/pip3.11 /usr/bin/pip

# -----------------------------------------------------------------------
# Create airflow user and directories
# -----------------------------------------------------------------------
RUN useradd -ms /bin/bash -d /home/airflow airflow && \
    mkdir -p /opt/airflow/dags && \
    chown -R airflow:airflow /opt/airflow

# -----------------------------------------------------------------------
# Install Airflow
# -----------------------------------------------------------------------
RUN pip install --no-cache-dir \
    "apache-airflow==${AIRFLOW_VERSION}" \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.11.txt"

# -----------------------------------------------------------------------
# Install torch with CUDA 11.4 support (explicit version compatible with CUDA 11.4)
# -----------------------------------------------------------------------
RUN pip install --no-cache-dir \
    torch==1.13.1+cu116 --index-url https://download.pytorch.org/whl/cu116


# -----------------------------------------------------------------------
# Clone MedJsonify
# -----------------------------------------------------------------------
RUN git clone --depth 1 --branch ${MEDJSONIFY_BRANCH} ${MEDJSONIFY_REPO} /tmp/MedJsonify \
    && cp -r /tmp/MedJsonify/01_upload   /opt/airflow/dags/upload   \
    && cp -r /tmp/MedJsonify/02_jsonify  /opt/airflow/dags/jsonify  \
    && cp -r /tmp/MedJsonify/03_NER      /opt/airflow/dags/NER      \
    && cp -r /tmp/MedJsonify/04_database /opt/airflow/dags/database \
    && rm -rf /tmp/MedJsonify

# Make ontology shell scripts executable
RUN find /opt/airflow/dags/NER/ontologies/scripts -name "*.sh" \
        -exec chmod +x {} + 2>/dev/null || true

RUN pip install pronto --break-system-packages

# -----------------------------------------------------------------------
# .airflowignore
# -----------------------------------------------------------------------
RUN printf 'upload/\njsonify/\nNER/\ndatabase/\nsimilarities/\nkge/\n' \
        > /opt/airflow/dags/.airflowignore

# -----------------------------------------------------------------------
# Copy pharmalink-kg modules
# -----------------------------------------------------------------------
COPY 01_similarities/ /opt/airflow/dags/similarities/
COPY 02_kge/          /opt/airflow/dags/kge/
COPY 03_benchmark/          /opt/airflow/dags/benchmark/


RUN chown -R airflow:airflow /opt/airflow/dags/

# -----------------------------------------------------------------------
# Install all Python dependencies
# -----------------------------------------------------------------------
RUN pip install --no-cache-dir \
    jsonifyer==0.1.10 \
    python-Levenshtein>=0.12.2 \
    fuzzywuzzy[speedup]>=0.18.0 \
    owlready2==0.47 \
    tqdm==4.67.1 \
    neo4j==5.28.0 \
    pandas>=2.0.0 \
    openpyxl>=3.0.0 \
    rdkit-pypi \
    nltk>=3.8.0 \
    beautifulsoup4>=4.9.3 \
    lxml>=4.9.0 \
    requests \
    apache-airflow-providers-common-sql \
    apache-airflow-providers-postgres \
    tenacity \
    pykeen \
    implicit \
    scikit-learn \
    pandas

RUN pip install --break-system-packages matplotlib networkx pyvis 2>&1
RUN pip install seaborn


RUN python3 -c "import nltk; \
    nltk.download('punkt', quiet=True); \
    nltk.download('punkt_tab', quiet=True); \
    nltk.download('stopwords', quiet=True); \
    nltk.download('averaged_perceptron_tagger', quiet=True)"

# -----------------------------------------------------------------------
# Fix permissions and switch to airflow user
# -----------------------------------------------------------------------
RUN chmod -R 775 /opt/airflow/dags

USER airflow
WORKDIR /opt/airflow