###############################################################################
#                                                                             #
# @file: Dockerfile                                                           #
# @description: Docker image for pharmalink-kg pipeline                      #
#               Clones MedJsonify and integrates it into the Airflow DAG     #
#               structure expected by pharmalink-kg.                         #
###############################################################################

FROM apache/airflow:2.9.1-python3.11

ARG MEDJSONIFY_REPO=https://github.com/matpato/MedJsonify.git
ARG MEDJSONIFY_BRANCH=main

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        wget \
        curl \
        gawk \
        grep \
        sed \
        bash \
        coreutils \
        openjdk-17-jre-headless \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

RUN pip install --no-cache-dir pronto || true


RUN git clone --depth 1 --branch ${MEDJSONIFY_BRANCH} ${MEDJSONIFY_REPO} /tmp/MedJsonify \
    && cp -r /tmp/MedJsonify/01_upload   /opt/airflow/dags/upload   \
    && cp -r /tmp/MedJsonify/02_jsonify  /opt/airflow/dags/jsonify  \
    && cp -r /tmp/MedJsonify/03_NER      /opt/airflow/dags/NER      \
    && cp -r /tmp/MedJsonify/04_database /opt/airflow/dags/database \
    && rm -rf /tmp/MedJsonify

RUN find /opt/airflow/dags/NER/ontologies/scripts -name "*.sh" \
        -exec chmod +x {} + 2>/dev/null || true

RUN printf 'upload/\njsonify/\nNER/\ndatabase/\nsimilarities/\nkge/\n' \
        > /opt/airflow/dags/.airflowignore

COPY 01_similarities/ /opt/airflow/dags/similarities/
COPY 02_kge/          /opt/airflow/dags/kge/

RUN chown -R airflow:root /opt/airflow/dags/ && \
    chmod -R 775 /opt/airflow/dags/

USER airflow

RUN pip install duckdb --break-system-packages

COPY requirements.txt /opt/airflow/requirements.txt
RUN pip install --no-cache-dir -r /opt/airflow/requirements.txt

RUN python -c "import nltk; \
    nltk.download('punkt', quiet=True); \
    nltk.download('punkt_tab', quiet=True); \
    nltk.download('stopwords', quiet=True); \
    nltk.download('averaged_perceptron_tagger', quiet=True)"

ENV PYTHONPATH="/opt/airflow/dags:${PYTHONPATH}"
ENV AIRFLOW_HOME=/opt/airflow
WORKDIR /opt/airflow