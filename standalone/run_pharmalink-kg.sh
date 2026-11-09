#!/bin/bash
set -e

# -----------------------------------------------------------------------
# 0. Paths
# -----------------------------------------------------------------------
PHARMALINK=$(dirname $(dirname $(realpath $0)))
INPUT=$PHARMALINK/standalone/input
OUTPUT=$PHARMALINK/standalone/output
ONTOLOGIES=$PHARMALINK/standalone/ontologies

mkdir -p $INPUT $OUTPUT $ONTOLOGIES

# Directory structure required:
#   $INPUT/dataset/indicated.csv, contraindicated.csv, drug_similar.csv, disease_similar.csv
#   $INPUT/benchmark/hetionet/hetionet_indicated.csv, hetionet_symptomatic.csv, hetionet_compound_sim.csv, hetionet_disease_sim.csv
#   $INPUT/benchmark/pharmacotherapydb/pharmacotherapydb_{dm,sym,compound_sim,disease_sim}.csv
#   $INPUT/benchmark/medic/medic_{indicated,contraindicated,compound_sim,disease_sim}.csv


# =============================================================================
# USAGE
# =============================================================================
#
# Quick start:
#   bash standalone/run_pharmalink-kg.sh                                       -- all steps, CPU, default models
#   bash standalone/run_pharmalink-kg.sh --step all                            -- everything: ChEBI + DrugBank + disease similarity + KGE
#
# Individual steps:
#   bash standalone/run_pharmalink-kg.sh --step 0a                             -- prime the persistent ontology cache only (chebi/doid/mondo/ordo; safe to re-run, only downloads what's missing)
#   bash standalone/run_pharmalink-kg.sh --step 0a --ontology-ordo-url <url>   -- pin a specific ORDO release instead of the default 'last_version' alias

#   bash standalone/run_pharmalink-kg.sh --step 0 --benchmark                  -- download/build Hetionet benchmark CSVs only
#   bash standalone/run_pharmalink-kg.sh --step 0 --benchmark pharmacotherapydb   # split + pool
#   bash standalone/run_pharmalink-kg.sh --step 1 --benchmark pharmacotherapydb   # both similarities
#   bash standalone/run_pharmalink-kg.sh --step 1 --obo-file /path/doid.obo   --disease-threshold 0.3                           -- structural/disease similarity only, CPU
#   bash standalone/run_pharmalink-kg.sh --step 1 --gpu 0                      -- similarity, GPU 0
#   bash standalone/run_pharmalink-kg.sh --step 2                              -- KGE recommender only, CPU
#   bash standalone/run_pharmalink-kg.sh --step 2 --gpu 0,1                    -- KGE, GPU 0 and 1
#
# Benchmark mode (Hetionet, validates the pipeline against published data):
#   bash standalone/run_pharmalink-kg.sh --step all --benchmark                -- full benchmark run (Step 2 skips relation ablations)
#   bash standalone/run_pharmalink-kg.sh --step 2 --benchmark                  -- KGE only, benchmark CSVs
#   bash standalone/run_pharmalink-kg.sh --step 2 --benchmark pharmacotherapydb
#
# Model selection (nargs="+", space-separated):
#   bash standalone/run_pharmalink-kg.sh --step 2 --models ComplEx             -- single model
#   bash standalone/run_pharmalink-kg.sh --step 2 -- models ComplEx RotatE     -- compare two models
#   bash standalone/run_pharmalink-kg.sh --step 2                              -- defaults to ComplEx RotatE TransE DistMult
#
# Skipping the relation-ablation sweep (faster, only trains/evaluates "Full model"):
#   bash standalone/run_pharmalink-kg.sh --step 2 --models ComplEx --skip-experiments
#
# Cross-validation tuning:
#   bash standalone/run_pharmalink-kg.sh --step 2 --epochs 200 --cv-k 3 --models ComplEx  -- 3-fold CV (faster, ~30 min)
#   bash standalone/run_pharmalink-kg.sh --step 2 --gpu 0 --loo --epochs 200              -- leave-one-out (requires GPU)
#
# Quick iteration / debugging:
#   bash standalone/run_pharmalink-kg.sh --step 2 --quick --epochs 50                      -- single model, no CV, fast sanity check
#   bash standalone/run_pharmalink-kg.sh --rebuild --step 2 --quick --epochs 50             -- force Docker image rebuild first
#
# From MedJsonify pipeline:
#   bash standalone/run_pharmalink-kg.sh --from-medjsonify                                 -- all steps, copies CSVs from MedJsonify
#   bash standalone/run_pharmalink-kg.sh --from-medjsonify --step 2 --gpu 0                 -- KGE only, from MedJsonify, GPU
#
# Monitoring a run:
#   tail -f $PHARMALINK/standalone/logs/$(ls -t $PHARMALINK/standalone/logs/ | head -1)
#
# Plots
# bash standalone/run_pharmalink-kg.sh --step 3                                          -- summary table, ComplEx (defaults)
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode disease-batch                -- batch disease plots
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-models RotatE --plot-mode summary  -- summary for RotatE
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode summary --n-diseases 10 --n-drugs-per-disease 5
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode agreement \
#  --plot-models  RotatE TransE DistMult RGCN --cv-k 5 --embedding-dim 64 --epochs 1200 
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode combined --drug DB00051 --disease CHEBI:41423
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode boxplot --boxplot-csv cv_results_per_fold.csv --embedding-dim 64 --epochs 1200
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode veto-agreement --plot-models RotatE DistMult
# bash standalone/run_pharmalink-kg.sh --step 3 --plot-mode drug --drug CHEBI:5855 --embedding-dim 64 --epochs 1200
# 
# All
# bash standalone/run_pharmalink-kg.sh --step all                                        -- runs steps 1, 2, 3 together
# =============================================================================


# -----------------------------------------------------------------------
# Defaults 
# -----------------------------------------------------------------------

GPU_FLAG=""
CUDA_DEVICE=""
STEP="all"
FROM_MEDJSONIFY=0
BENCHMARK=""
QUICK=""
EPOCHS=""
EPOCHS_VALUE=""
EMBEDDING_DIM=""
CV_K=""
SEED_FLAG=""
MODEL=""
SKIP_EXPERIMENTS=false
LOO=false
DISEASE_THRESHOLD=""
OBO_URL=""
OBO_FILE=""
ORDO_URL=""
PLOT_MODE=""
PLOT_MODEL=""
N_DISEASES=""
N_DRUGS_PER_DISEASE=""
DRUG=""
DISEASE=""
MIN_DRUGS=""
MAX_PLOTS=""
BOXPLOT_CSV=""
DEGREE_STRATIFY_FLAG=""
DEGREE_THRESHOLD_FLAG=""


while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            GPU_FLAG="--runtime=nvidia"
            CUDA_DEVICE="-e CUDA_VISIBLE_DEVICES=$2"
            shift 2 ;;
        --step)
            STEP="$2"
            shift 2 ;;
        --from-medjsonify)
            FROM_MEDJSONIFY=1
            shift ;;
        --rebuild)
            sudo docker rmi pharmalink-kg:latest 2>/dev/null || true
            shift ;;
        --loo)
            LOO=true
            shift ;;
        --benchmark)
             if [[ -n "$2" && "$2" != --* ]]; then
                BENCHMARK="$2"
                shift 2
            else
                BENCHMARK="hetionet"   #  --benchmark defaults to hetionet, same as before
                shift
            fi ;;
        --quick)
            QUICK="--quick"
            shift ;;
        --epochs)
            EPOCHS_VALUE="$2"
            EPOCHS="--epochs $2"
            shift 2 ;;
        --embedding-dim)
            EMBEDDING_DIM="--embedding-dim $2"
            shift 2 ;;   
        --seed)
            SEED_FLAG="--seed $2"
            shift 2 ;;
        --cv-k)
            CV_K_VALUE="$2"
            CV_K="--cv-k $2"
            shift 2 ;;
        --models)
            shift
            MODEL_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do
                MODEL_ARGS+=("$1")
                shift
            done
            MODEL="--models ${MODEL_ARGS[*]}"
            ;;
        --skip-experiments)
            SKIP_EXPERIMENTS="true"
            shift
            ;;
        --degree-stratify)
            DEGREE_STRATIFY_FLAG="--degree-stratify"
            shift ;;
        --degree-threshold)
            DEGREE_THRESHOLD_FLAG="--degree-threshold $2"
            shift 2 ;;        
        --disease-threshold)
            DISEASE_THRESHOLD="--threshold $2"
            shift 2 ;;
        --obo-url)
            OBO_URL="--obo-url $2"
            shift 2 ;;
        --obo-file)
            OBO_FILE="--obo-file $2"
            shift 2 ;;
        --ontology-ordo-url)
            ORDO_URL="--ordo-url $2"
            shift 2 ;;
        --plot-mode)
            PLOT_MODE="$2"
            shift 2 ;;
        --plot-models)
            shift
            PLOT_MODEL_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do
                PLOT_MODEL_ARGS+=("$1")
                shift
            done
            PLOT_MODELS="${PLOT_MODEL_ARGS[*]}"
            ;;  
        --boxplot-csv)
            BOXPLOT_CSV="$2"
            shift 2 ;;    
        --n-diseases)
            N_DISEASES="--n-diseases $2"
            shift 2 ;;
        --n-drugs-per-disease)
            N_DRUGS_PER_DISEASE="--n-drugs-per-disease $2"
            shift 2 ;;    
        --drug)
            shift
            DRUG_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do
                DRUG_ARGS+=("$1")
                shift
            done
            DRUG="--drug ${DRUG_ARGS[*]}"
            ;;
        --disease)
            shift
            DISEASE_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do
                DISEASE_ARGS+=("$1")
                shift
            done
            DISEASE="--disease ${DISEASE_ARGS[*]}"
            ;;
        --min-drugs)
            MIN_DRUGS="--min-drugs $2"
            shift 2 ;;
        --max-plots)
            MAX_PLOTS="--max-plots $2"
            shift 2 ;;    
        *)
            echo "Unknown argument: $1"
            exit 1 ;;
    esac
done

if [ -n "$GPU_FLAG" ]; then
  echo "Using GPU: $CUDA_DEVICE"
else
  echo "Using CPU"
fi
echo "Running step: $STEP"

# -----------------------------------------------------------------------
# optional: copy from MedJsonify
# -----------------------------------------------------------------------
if [ "$FROM_MEDJSONIFY" == "1" ]; then
  MEDJSONIFY=$(realpath $PHARMALINK/../MedJsonify 2>/dev/null || echo "$(dirname $PHARMALINK)/MedJsonify")
  echo "Using MedJsonify at $MEDJSONIFY"
  if [ ! -d "$MEDJSONIFY/04_database/output" ]; then
    echo "ERROR: MedJsonify output not found at $MEDJSONIFY/04_database/output"
    echo "Run MedJsonify pipeline first to generate indicated.csv and contraindicated.csv"
    exit 1
  fi
  echo "Copying inputs from MedJsonify..."
  cp $MEDJSONIFY/04_database/output/indicated.csv $INPUT/dataset/
  cp $MEDJSONIFY/04_database/output/contraindicated.csv $INPUT/dataset/
  # copy drug_similar.csv if it exists
  if [ -f "$MEDJSONIFY/04_database/output/drug_similar.csv" ]; then
    cp $MEDJSONIFY/04_database/output/drug_similar.csv $INPUT/dataset/
    echo "Copied drug_similar.csv too."
  fi
  echo "Done."
fi

# -----------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------
LOG_DIR=$PHARMALINK/standalone/logs
mkdir -p $LOG_DIR
LOG_FILE=$LOG_DIR/run_$(date +%Y%m%d_%H%M%S).log

echo "Logging to $LOG_FILE"

# redirect all output to both screen and log file
exec > >(tee -a $LOG_FILE) 2>&1

MODEL="${MODEL:---models ComplEx RotatE TransE DistMult}"
PLOT_MODE="${PLOT_MODE:-summary}"
PLOT_MODEL="${PLOT_MODEL:-ComplEx}"
if [ -z "$EMBEDDING_DIM" ]; then
    EMBEDDING_DIM="--embedding-dim 64"
    echo "Warning: --embedding-dim not set, defaulting to 64." >&2
fi
if [ -z "$EPOCHS" ]; then
    EPOCHS="--epochs 200"
    echo "Warning: --epochs not set, defaulting to 200." >&2
fi

echo "========================================"
echo "pharmalink-kg pipeline"
echo "Date: $(date)"
echo "Step: $STEP"
echo "GPU: ${CUDA_DEVICE:-CPU}"
echo "Epochs: ${EPOCHS/--epochs /}"
echo "Embedding dim: ${EMBEDDING_DIM/--embedding-dim /}"
echo "DEBUG: EPOCHS='$EPOCHS' EMBEDDING_DIM='$EMBEDDING_DIM'" >&2
echo "CV-K: ${CV_K_VALUE:-default}"
echo "DEBUG: DEGREE_STRATIFY_FLAG='${DEGREE_STRATIFY_FLAG}' DEGREE_THRESHOLD_FLAG='${DEGREE_THRESHOLD_FLAG}'"
echo "LOO: ${LOO:-false}"
echo "Models: ${MODEL/--models /}"
echo "Quick: ${QUICK:-no}"
echo "Benchmark: ${BENCHMARK:-none} (${BENCHMARK:+enabled})"
echo "Plot mode: $PLOT_MODE"
echo "Plot model: $PLOT_MODEL"
echo "Boxplot CSV: ${BOXPLOT_CSV:-not set}"
echo "========================================"

# -----------------------------------------------------------------------
# verify inputs
# -----------------------------------------------------------------------
for f in indicated.csv contraindicated.csv; do
  if [ ! -f "$INPUT/dataset/$f" ]; then
    echo "ERROR: $f not found in $INPUT/dataset"
    echo ""
    echo "Either:"
    echo "  1. Run with --from-medjsonify to copy from MedJsonify"
    echo "  2. Manually place indicated.csv and contraindicated.csv in standalone/input/"
    exit 1
  fi
done

# -----------------------------------------------------------------------
# build image if needed
# -----------------------------------------------------------------------
if ! sudo docker image inspect pharmalink-kg:latest &>/dev/null; then
  echo "Building pharmalink-kg image..."
  sudo docker build -t pharmalink-kg:latest $PHARMALINK
else
  echo "Image pharmalink-kg:latest already exists -- skipping build"
fi

# -----------------------------------------------------------------------
# fix permissions on mounted modules
# -----------------------------------------------------------------------
sudo chmod -R 755 $PHARMALINK/01_similarities
sudo chmod -R 755 $PHARMALINK/02_kge
sudo chmod -R 755 $PHARMALINK/03_benchmark
sudo chmod -R 755 $PHARMALINK/04_plots
sudo chmod -R 777 $INPUT
sudo chmod -R 777 $OUTPUT
sudo chmod -R 777 $ONTOLOGIES

 
# Step 1's disease_similarity.py takes an explicit --obo-file or --obo-url;
# if the caller didn't pass either, point it at the persisted cache Step 0a
# fills in ($ONTOLOGIES/doid.owl, mounted at /data/ontologies/doid.owl)
# instead of falling through to disease_similarity's own default OBO_URL
# fetch on every single run.
if [ -z "$OBO_FILE" ] && [ -z "$OBO_URL" ]; then
    EFFECTIVE_OBO_FILE="--obo-file /data/ontologies/doid.owl"
    echo "No --obo-file/--obo-url given -- defaulting to the cached /data/ontologies/doid.owl (run --step 0a first if it isn't there yet)."
else
    EFFECTIVE_OBO_FILE="$OBO_FILE"
fi
 
# Same idea for ORDO/MONDO/HP -- disease_similarity.py accepts these as
# --ordo_file (note: underscore, unlike the others) / --mondo-file / --hp-file,
# and falls back to its own default download URL if the given path doesn't
# exist yet, so it's always safe to pass these even before Step 0a has run.
# This wrapper doesn't expose separate override flags for these three (only
# --obo-file/--obo-url for DOID), so they always point at the shared cache.
EFFECTIVE_ORDO_FILE="--ordo_file /data/ontologies/ordo_orphanet.owl"
EFFECTIVE_MONDO_FILE="--mondo-file /data/ontologies/mondo.owl"
EFFECTIVE_HP_FILE="--hp-file /data/ontologies/hp.obo"

# -----------------------------------------------------------------------
# Step 0: Hetionet / PharmacotherapyDB / MEDIC benchmark (optional)
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "0" ]; then
    if [ "$BENCHMARK" == "hetionet" ]; then
        echo ""
        echo "Step 0: Building Hetionet benchmark CSVs..."
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $PHARMALINK/03_benchmark:/opt/airflow/dags/benchmark \
            pharmalink-kg:latest /opt/airflow/dags/benchmark/build_hetionet_csv.py \
            --output-dir /data/benchmark/hetionet
        echo "Hetionet CSVs written to $INPUT/benchmark/hetionet"

    elif [ "$BENCHMARK" == "pharmacotherapydb" ]; then
        echo ""
        echo "Step 0: Building PharmacotherapyDB benchmark CSVs..."
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $PHARMALINK/03_benchmark:/opt/airflow/dags/benchmark \
            pharmalink-kg:latest /opt/airflow/dags/benchmark/build_pharmacotherapydb_csv.py \
            --input-dir /data/benchmark \
            --indications-filename pharmacotherapydb_indications.tsv \
            --output-dir /data/benchmark
        echo "PharmacotherapyDB CSVs written to $INPUT"

    elif [ "$BENCHMARK" == "medic" ]; then
        echo ""
        echo "Step 0: Building MEDIC benchmark CSVs..."
        # Raw MEDIC files (Indications List.csv, Contraindications List.csv,
        # Disease List.csv, medic drug list.csv) are expected under
        # $INPUT/benchmark/, matching pharmacotherapydb's convention -- same
        # directory it reads its own raw .tsv from.
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $PHARMALINK/03_benchmark:/opt/airflow/dags/benchmark \
            pharmalink-kg:latest /opt/airflow/dags/benchmark/build_medic_csv.py \
            --indications-csv "/data/benchmark/medic/Indications List.csv" \
            --contraindications-csv "/data/benchmark/medic/Contraindications List.csv" \
            --diseases-csv "/data/benchmark/medic/Diseases List.csv" \
            --medic-drug-csv "/data/benchmark/medic/MeDIC Drug List.csv" \
            --output-dir /data/benchmark
        echo "MEDIC indicated.csv / contraindicated.csv written to $INPUT/benchmark"

    else
        echo ""
        echo "Step 0: no benchmark selected, nothing to build."
    fi
fi



# -----------------------------------------------------------------------
# Step 0b: Build final ID->name datasets (drug-disease + drug-similarity)
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "0b" ]; then
    echo ""
    echo "Step 0b: Building final drug-disease and drug-similarity datasets..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        -v $PHARMALINK/01_similarities:/opt/airflow/dags/01_similarities \
        -e SIMILARITIES_DIR=/opt/airflow/dags/01_similarities \
        pharmalink-kg:latest /opt/airflow/dags/kge/build_kg_mapping.py \
        --dataset-dir /data/dataset \
        --drug-similar-csv /data/dataset/drug_similar.csv \
        --disease-similar-csv /data/dataset/disease_similar.csv \
        --drugbank-vocab-csv /data/dataset/drugbank_vocabulary.csv \
        --output-dir  /data/dataset/  
    echo "Final datasets written to $INPUT/dataset"
fi

        # --indicated-csv        /data/benchmark/medic_indicated.csv \
        # --contraindicated-csv  /data/benchmark/medic_contraindicated.csv \
        # --drug-similar-csv     /data/benchmark/medic_compound_sim.csv \
        # --disease-similar-csv  /data/benchmark/medic_disease_sim.csv \
        # --output-dir           /data/benchmark/medic

if [ "$STEP" == "all" ] || [ "$STEP" == "0c" ]; then
    echo ""
    echo "Step 0c: Building final drug-disease and drug-similarity datasets..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        -v $PHARMALINK/01_similarities:/opt/airflow/dags/01_similarities \
        -e SIMILARITIES_DIR=/opt/airflow/dags/01_similarities \
        pharmalink-kg:latest /opt/airflow/dags/kge/diagnose_disease_similarity.py \
        --indicated-csv       /data/dataset/indicated.csv \
        --contraindicated-csv /data/dataset/contraindicated.csv \
        --disease-similar-csv /data/dataset/disease_similar.csv \
        --output-dir           /data/dataset
    echo "Final datasets written to $INPUT/dataset"
fi

if [ "$STEP" == "all" ] || [ "$STEP" == "0d" ]; then
    echo ""
    echo "Step 0d: Searching for the DO release matching the old disease_similar.csv..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
        pharmalink-kg:latest /opt/airflow/dags/kge/find_matching_doid_release.py \
        --indicated-csv       /data/dataset/indicated.csv \
        --contraindicated-csv /data/dataset/contraindicated.csv \
        --obo-release-dir           /data/doid_releases \
        --old-diagnostic-csv        /data/dataset/disease_similarity_diagnostic_old.csv \
        --disease-similarity-script /opt/airflow/dags/similarities/disease_similarity.py \
        --output-dir                /data/release_search
    echo "Release-matching results written to $INPUT/release_search"
fi

if [ "$STEP" == "all" ] || [ "$STEP" == "0e" ]; then
    echo ""
    echo "Step 0e: Detect N duplicate-entity pair(s) in drug_similar.csv ..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        -e SIMILARITIES_DIR=/opt/airflow/dags/01_similarities \
        pharmalink-kg:latest /opt/airflow/dags/kge/dedupe_drug_identities.py \
        --drug-similar-csv /data/dataset/drug_similar.csv \
        --output-dir           /data/dataset
    echo "Release-matching results written to $INPUT/release_search"
fi
                               
if [ "$STEP" == "all" ] || [ "$STEP" == "0f" ]; then
    echo ""
    echo "Step 0f: Checking whether the same duplicate-entity drugs pair(s) indications/contraindications ..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        pharmalink-kg:latest /opt/airflow/dags/kge/apply_canonical_id_map.py \
        --canonical-id-map    /data/dataset/canonical_id_map.csv \
        --indicated-csv       /data/dataset/indicated.csv \
        --contraindicated-csv /data/dataset/contraindicated.csv \
        --output-dir          /data/dataset
    echo "Release-matching results written to $INPUT/release_search"
fi
           

if [ "$STEP" == "all" ] || [ "$STEP" == "0g" ]; then
    if [ -n "$BENCHMARK" ]; then
        RECS_DIR="$OUTPUT/benchmark/$BENCHMARK"
    else
        RECS_DIR="$OUTPUT/dataset"
    fi

    echo ""
    echo "Step 0g: Remove denylisted ..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $OUTPUT:/output \
        -v $INPUT:/data \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge  \
        pharmalink-kg:latest /opt/airflow/dags/kge/remove_denylisted_rows.py \
        --pattern "kge_recommendations_*.csv" \
        --drug-col drug \
        --disease-col disease \
        --input-dir "/output/${RECS_DIR#$OUTPUT/}_named" \
        --output-dir "/output/${RECS_DIR#$OUTPUT/}_named" \
        # --dry-run   # check counts first, then drop --dry-run to actually write
    echo "Name-mapped recommendations written to $RECS_DIR"
fi    

if [ "$STEP" == "all" ] || [ "$STEP" == "0h" ]; then
    if [ -n "$BENCHMARK" ]; then
        RECS_DIR="$OUTPUT/benchmark/$BENCHMARK"
    else
        RECS_DIR="$OUTPUT/dataset"
    fi

    echo ""
    echo "Step 0g: Remove denylisted from source..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $OUTPUT:/output \
        -v $INPUT:/data \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge  \
        pharmalink-kg:latest /opt/airflow/dags/kge/remove_denylisted_rows.py \
        --pattern "indicated.csv,contraindicated.csv" \
        --drug-col drug --disease-col disease \
        --input-dir /data/dataset \
        --output-dir /data/dataset \
        # --dry-run   # check counts first, then drop --dry-run to actually write
    echo "Name-mapped recommendations written to $RECS_DIR"
fi 

# -----------------------------------------------------------------------
# Step 1: Structural similarity (ChEBI) + DrugBank
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "1" ]; then
    if [ "$BENCHMARK" == "hetionet" ]; then
        echo ""
        echo "Step 1: skipped -- hetionet compound/disease similarity is built directly in Step 0."

    elif [ "$BENCHMARK" == "medic" ]; then
        echo ""
        echo "Step 1: Computing MEDIC drug similarity (offline, from its own SMILES)..."
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
            pharmalink-kg:latest /opt/airflow/dags/similarities/build_medic_drug_similarity.py \
            --medic-drug-csv "/data/benchmark/medic/MeDIC Drug List.csv" \
            --indicated-csv /data/benchmark/medic_indicated.csv \
            --contraindicated-csv /data/benchmark/medic_contraindicated.csv \
            --output-dir /data/benchmark \
            --threshold 0.7
        echo "MEDIC drug_similar.csv written to $INPUT/benchmark"

        echo ""
        echo "Step 1b: Computing MEDIC disease similarity (MONDO/DOID/HP-aware)..."
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $ONTOLOGIES:/data/ontologies \
            -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
            pharmalink-kg:latest /opt/airflow/dags/similarities/disease_similarity.py \
            --indicated-csv       /data/benchmark/medic_indicated.csv \
            --contraindicated-csv /data/benchmark/medic_contraindicated.csv \
            --output-dir          /data/benchmark \
             $DISEASE_THRESHOLD $OBO_URL $EFFECTIVE_OBO_FILE $EFFECTIVE_ORDO_FILE $EFFECTIVE_MONDO_FILE $EFFECTIVE_HP_FILE
        echo "MEDIC disease_similar.csv written to $INPUT/benchmark"

        # Rename to MEDIC-prefixed names, matching hetionet_*/pharmacotherapydb_*
        # convention -- both build_medic_drug_similarity.py and
        # disease_similarity.py write generic drug_similar.csv/
        # disease_similar.csv, and MEDIC shares $INPUT/benchmark with
        # pharmacotherapydb's SIM_DIR, so leaving them generically named
        # risks one benchmark's run silently overwriting the other's output.
        if [ -f "$INPUT/benchmark/drug_similar.csv" ]; then
            mv "$INPUT/benchmark/drug_similar.csv" "$INPUT/benchmark/medic_compound_sim.csv"
            echo "Renamed -> $INPUT/benchmark/medic_compound_sim.csv"
        fi
        if [ -f "$INPUT/benchmark/disease_similar.csv" ]; then
            mv "$INPUT/benchmark/disease_similar.csv" "$INPUT/benchmark/medic_disease_sim.csv"
            echo "Renamed -> $INPUT/benchmark/medic_disease_sim.csv"
        fi


    else
        if [ "$BENCHMARK" == "pharmacotherapydb" ]; then
            # Disabled (W1, Oct 2026). This step used to copy Hetionet's CpD
            # (palliates) file in as contraindicated.csv. PharmacotherapyDB has
            # no contraindication relation, and its similarity files in
            # $INPUT/benchmark/pharmacotherapydb/ are fixed, verified inputs.
            echo "Step 1 is disabled for PharmacotherapyDB: use the existing similarity files."
            exit 1
        else
            SIM_DIR="$INPUT/dataset"
        fi

        echo ""
        echo "Step 1: Computing drug and disease similarity... disease=0.7, drug=0.7"
        mkdir -p "$SIM_DIR"
        chmod 777 "$SIM_DIR"
        sudo docker run --rm \
            $GPU_FLAG \
            $CUDA_DEVICE \
            --entrypoint bash \
            -v $SIM_DIR:/data \
            -v $ONTOLOGIES:/data/ontologies \
            -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
            pharmalink-kg:latest -c "
                python3 /opt/airflow/dags/similarities/drugs_similarity.py \
                    --input-dir /data \
                    --output-dir /data \
                    --drugbank-vocab-csv /data/drugbank_vocabulary.csv \
                && python3 /opt/airflow/dags/similarities/disease_similarity.py \
                    --indicated-csv       /data/indicated.csv \
                    --contraindicated-csv /data/contraindicated.csv \
                    --output-dir          /data \
                    $DISEASE_THRESHOLD $OBO_URL $EFFECTIVE_OBO_FILE
            "
        echo "drug_similar.csv and disease_similar.csv written to $SIM_DIR"

        if [ "$BENCHMARK" == "pharmacotherapydb" ]; then
            if [ -f "$SIM_DIR/drug_similar.csv" ]; then
                mv "$SIM_DIR/drug_similar.csv" "$SIM_DIR/pharmacotherapydb_compound_sim.csv"
                echo "Renamed -> $SIM_DIR/pharmacotherapydb_compound_sim.csv"
            fi
            if [ -f "$SIM_DIR/disease_similar.csv" ]; then
                mv "$SIM_DIR/disease_similar.csv" "$SIM_DIR/pharmacotherapydb_disease_sim.csv"
                echo "Renamed -> $SIM_DIR/pharmacotherapydb_disease_sim.csv"
            fi
        fi
    fi
fi
        # echo ""
        # echo "Step 1: Computing structural similarity (ChEBI)..."
        # sudo docker run --rm \
        #     $GPU_FLAG \
        #     $CUDA_DEVICE \
        #     --entrypoint python3 \
        #     -v $SIM_DIR:/data \
        #     -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
        #     pharmalink-kg:latest /opt/airflow/dags/similarities/drugs_similarity.py \
        #     --input-dir /data \
        #     --output-dir /data \
        #     --drugbank-vocab-csv /data/drugbank_vocabulary.csv
        # echo "drug_similar.csv written to $SIM_DIR"

        # echo ""
        # echo "Step 1: Computing disease similarity..."
        # sudo docker run --rm \
        #     --entrypoint python3 \
        #     -v $SIM_DIR:/data \
        #     -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
        #     pharmalink-kg:latest /opt/airflow/dags/similarities/disease_similarity.py \
        #     --indicated-csv       /data/indicated.csv \
        #     --contraindicated-csv /data/contraindicated.csv \
        #     --output-dir          /data \
        #     $DISEASE_THRESHOLD \
        #     $OBO_URL \
        #     $OBO_FILE
        # echo "disease_similar.csv written to $SIM_DIR"

    
# -----------------------------------------------------------------------
# Step 2: KGE recommender
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "2" ]; then
    if [ ! -f "$INPUT/dataset/drug_similar.csv" ]; then
        echo "ERROR: drug_similar.csv not found in $INPUT/dataset"
        echo "Run Step 1 first: bash standalone/run.sh --step 1"
        exit 1
    fi

    BENCHMARK_FLAG=""
    OUTPUT_DIR="$OUTPUT/dataset"
    if [ -n "$BENCHMARK" ]; then
        BENCHMARK_FLAG="--benchmark $BENCHMARK"
        OUTPUT_DIR="$OUTPUT/benchmark/$BENCHMARK"
    fi

    LOO_FLAG=""
    if [ "$LOO" == "true" ]; then
        LOO_FLAG="--loo"
    fi

    SKIP_EXPERIMENTS_FLAG=""
    if [ "$SKIP_EXPERIMENTS" == "true" ]; then
        SKIP_EXPERIMENTS_FLAG="--skip-experiments"
    fi

    # boolean flag -- mirrors how $QUICK / $LOO_FLAG / $SKIP_EXPERIMENTS_FLAG are likely built
    DEGREE_STRATIFY_FLAG=""
    if [ "$DEGREE_STRATIFY" = "true" ]; then
        DEGREE_STRATIFY_FLAG="--degree-stratify"
    fi

    # value flag -- mirrors how $EPOCHS / $CV_K / $EMBEDDING_DIM are likely built
    DEGREE_THRESHOLD_FLAG=""
    if [ -n "$DEGREE_THRESHOLD" ]; then
        DEGREE_THRESHOLD_FLAG="--degree-threshold $DEGREE_THRESHOLD"
    fi

    echo ""
    echo "Step 2: Training KGE recommender..."
    sudo docker run --rm \
        $GPU_FLAG \
        $CUDA_DEVICE \
        --entrypoint python3 \
        -v $INPUT:/data \
        -v $OUTPUT:/output \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        pharmalink-kg:latest /opt/airflow/dags/kge/kge_recommender.py \
        --input-dir /data \
        --output-dir /output \
        $QUICK \
        $EPOCHS \
        $EMBEDDING_DIM \
        $CV_K \
        $SEED_FLAG \
        $MODEL \
        $BENCHMARK_FLAG \
        $LOO_FLAG \
        $SKIP_EXPERIMENTS_FLAG \
        $DEGREE_STRATIFY_FLAG \
        $DEGREE_THRESHOLD_FLAG
fi


# -----------------------------------------------------------------------
# Step 3: Plots
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "3" ]; then
    if [ -n "$BENCHMARK" ]; then
        PLOTS_INPUT_DIR="/output/benchmark/${BENCHMARK}"
        PLOTS_OUTPUT_DIR="/output/benchmark/${BENCHMARK}/plots"
    else
        PLOTS_INPUT_DIR="/output/dataset"
        PLOTS_OUTPUT_DIR="/output/plots"
    fi

    DIM_BARE="${EMBEDDING_DIM/--embedding-dim /}"
    EPOCHS_BARE="${EPOCHS/--epochs /}"
    if [ -z "$DIM_BARE" ] || [ -z "$EPOCHS_BARE" ] || [ -z "$CV_K_VALUE" ]; then
        echo "Error: --embedding-dim, --epochs, and --cv-k must all be set (matching the step-2 run) to locate the tagged recommendation files." >&2
        exit 1
    fi
    RUN_TAG="k${CV_K_VALUE}_dim${DIM_BARE}_ep${EPOCHS_BARE}"

    if [ "${PLOT_MODE:-summary}" == "agreement" ]; then
        if [ -n "$PLOT_MODELS" ]; then
            MODELS_LIST=($PLOT_MODELS)
        elif [ -n "$MODEL_ARGS" ]; then
            MODELS_LIST=("${MODEL_ARGS[@]}")
        else
            echo "Error: --mode agreement requires --plot-models or a prior --models list (from step 2)." >&2
            exit 1
        fi
        CSV_ARGS=()
        for m in "${MODELS_LIST[@]}"; do
            CSV_ARGS+=("${PLOTS_INPUT_DIR}/kge_recommendations_${m}_${RUN_TAG}.csv")
        done
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $OUTPUT:/output \
            -v $PHARMALINK/04_plots:/opt/airflow/dags/plots \
            pharmalink-kg:latest /opt/airflow/dags/plots/plots.py \
            --csv "${CSV_ARGS[@]}" \
            --model-names "${MODELS_LIST[@]}" \
            --mode agreement \
            --output-dir "$PLOTS_OUTPUT_DIR"

    elif [ "${PLOT_MODE:-summary}" == "boxplot" ]; then
        if [ -z "$BOXPLOT_CSV" ]; then
            echo "Error: --mode boxplot requires --boxplot-csv <filename> (relative to $PLOTS_INPUT_DIR)." >&2
            exit 1
        fi
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $OUTPUT:/output \
            -v $PHARMALINK/04_plots:/opt/airflow/dags/plots \
            pharmalink-kg:latest /opt/airflow/dags/plots/plots.py \
            --csv "${PLOTS_INPUT_DIR}/${BOXPLOT_CSV}" \
            --mode boxplot \
            --output-dir "$PLOTS_OUTPUT_DIR"

    else
        if [ -n "$PLOT_MODELS" ]; then
            MODELS_TO_RUN=($PLOT_MODELS)
        else
            MODELS_TO_RUN=("${PLOT_MODEL:-ComplEx}")
        fi
        CSV_ARGS=()
        for m in "${MODELS_TO_RUN[@]}"; do
            CSV_ARGS+=("${PLOTS_INPUT_DIR}/kge_recommendations_${m}_${RUN_TAG}.csv")
        done
        sudo docker run --rm \
            --entrypoint python3 \
            -v $INPUT:/data \
            -v $OUTPUT:/output \
            -v $PHARMALINK/04_plots:/opt/airflow/dags/plots \
            pharmalink-kg:latest /opt/airflow/dags/plots/plots.py \
            --csv "${CSV_ARGS[@]}" \
            --model-names "${MODELS_TO_RUN[@]}" \
            --mode ${PLOT_MODE:-summary} \
            $DRUG \
            $DISEASE \
            $MIN_DRUGS \
            $MAX_PLOTS \
            $N_DISEASES \
            $N_DRUGS_PER_DISEASE \
            --output-dir "$PLOTS_OUTPUT_DIR"
    fi
fi

# -----------------------------------------------------------------------
# Step 4: Map drugs and diseases IDs back to names on the recommendation output
# -----------------------------------------------------------------------

if [ "$STEP" == "all" ] || [ "$STEP" == "4" ]; then
    if [ -n "$BENCHMARK" ]; then
        RECS_DIR="$OUTPUT/benchmark/$BENCHMARK"
    else
        RECS_DIR="$OUTPUT/dataset"
    fi
 
    echo ""
    echo "Step 4: Mapping IDs to names on recommendation output (local ontology cache, offline)..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $OUTPUT:/output \
        -v $INPUT:/data \
        -v $ONTOLOGIES:/data/ontologies \
        -v $PHARMALINK/05_ids:/opt/airflow/dags/ids \
        pharmalink-kg:latest /opt/airflow/dags/ids/map_ids_to_names.py \
        --drugbank-vocab-csv /data/dataset/drugbank_vocabulary.csv \
        --mode local \
        --ontology-dir /data/ontologies \
        --ordo-owl-cache /data/ontologies/ordo_orphanet.owl \
        --doid-owl-cache /data/ontologies/doid.owl \
        --input-dir "/output/${RECS_DIR#$OUTPUT/}" \
        --output-dir "/output/${RECS_DIR#$OUTPUT/}_named"
    echo "Name-mapped recommendations written to $RECS_DIR"
fi

# -----------------------------------------------------------------------
# Step 5: Diagnostic sweep (epoch/embedding-dim sensitivity)
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "5a" ]; then
    if [ -n "$BENCHMARK" ]; then
        DIAGNOSTIC_INPUT_DIR="$INPUT/benchmark/$BENCHMARK"
    else
        DIAGNOSTIC_INPUT_DIR="$INPUT/dataset"
    fi

    mkdir -p "$OUTPUT/diagnostic/dataset"
    sudo chmod -R 777 "$OUTPUT/diagnostic/dataset"

    echo ""
    echo "Step 5: Running diagnostic sweep for dataset ..."
    sudo docker run --rm \
        --entrypoint /bin/bash \
        -v "$DIAGNOSTIC_INPUT_DIR":/data \
        -v $OUTPUT/diagnostic/dataset:/output/diagnostic/dataset \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        pharmalink-kg:latest \
        -c "pip install 'pandas==2.2.0' --quiet --no-deps && \
            python3 /opt/airflow/dags/kge/diagnostic.py \
            --input-dir /data \
            --output-dir /output/diagnostic/dataset \
            --models ComplEx RotatE TransE DistMult RGCN \
            --epochs 600 800 1200 1500 \
            --dims 64 128 256"
fi

if [ "$STEP" == "all" ] || [ "$STEP" == "5b" ]; then
    if [ -n "$BENCHMARK" ]; then
        DIAGNOSTIC_INPUT_DIR="$INPUT/benchmark/$BENCHMARK"
    else
        DIAGNOSTIC_INPUT_DIR="$INPUT/dataset"
    fi

    mkdir -p "$OUTPUT/diagnostic/dataset"
    sudo chmod -R 777 "$OUTPUT/diagnostic/dataset"

    echo ""
    echo "Step 5b: Running diagnostic sweep for benchmark ..."
    sudo docker run --rm \
        --entrypoint /bin/bash \
        -v "$INPUT/benchmark/hetionet":/data \
        -v $OUTPUT/diagnostic/hetionet:/output/diagnostic \
        -v $PHARMALINK/02_kge:/opt/airflow/dags/kge \
        pharmalink-kg:latest \
        -c "pip install 'pandas==2.2.0' --quiet --no-deps && \
            python3 /opt/airflow/dags/kge/diagnostic.py \
            --input-dir /data \
            --output-dir /output/diagnostic \
            --indicated-csv hetionet_indicated.csv \
            --contraindicated-csv hetionet_symptomatic.csv \
            --similar-csv hetionet_compound_sim.csv \
            --disease-similar-csv hetionet_disease_sim.csv \
            --models ComplEx RGCN \
            --epochs 800 1200 1500 \
            --dims 64 128 256"
    fi
    

# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------
echo ""
echo "Done. Results in $OUTPUT:"
ls -la $OUTPUT/