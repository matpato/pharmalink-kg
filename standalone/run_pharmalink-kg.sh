#!/bin/bash
set -e

# -----------------------------------------------------------------------
# 0. Paths
# -----------------------------------------------------------------------
PHARMALINK=$(dirname $(dirname $(realpath $0)))
INPUT=$PHARMALINK/standalone/input
OUTPUT=$PHARMALINK/standalone/output

mkdir -p $INPUT $OUTPUT

# Directory structure required:
#   $INPUT/dataset/indicated.csv, contraindicated.csv, similar.csv, disease_similar.csv
#   $INPUT/benchmark/hetionet_indicated.csv, hetionet_contraindicated.csv, hetionet_compound_sim.csv, hetionet_disease_sim.csv


# -----------------------------------------------------------------------
# Defaults 
# -----------------------------------------------------------------------

GPU_FLAG=""
CUDA_DEVICE=""
STEP="all"
FROM_MEDJSONIFY=0
BENCHMARK=false
QUICK=""
EPOCHS=""
EPOCHS_VALUE=""
EMBEDDING_DIM=""
CV_K=""
MODEL=""
SKIP_EXPERIMENTS=false
DISEASE_THRESHOLD=""
OBO_URL=""
OBO_FILE=""
PLOT_MODE=""
PLOT_MODEL=""
N_DISEASES=""
N_DRUGS_PER_DISEASE=""
DRUG=""
DISEASE=""
MIN_DRUGS=""
MAX_PLOTS=""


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
        --benchmark)
            BENCHMARK=true
            shift ;;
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
        --disease-threshold)
            DISEASE_THRESHOLD="--threshold $2"
            shift 2 ;;
        --obo-url)
            OBO_URL="--obo-url $2"
            shift 2 ;;
        --obo-file)
            OBO_FILE="--obo-file $2"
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
  # copy similar.csv if it exists
  if [ -f "$MEDJSONIFY/04_database/output/similar.csv" ]; then
    cp $MEDJSONIFY/04_database/output/similar.csv $INPUT/dataset/
    echo "Copied similar.csv too."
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
echo "Models: ${MODEL/--models /}"
echo "Quick: ${QUICK:-no}"
echo "Benchmark: ${BENCHMARK:-false}"
echo "Plot mode: $PLOT_MODE"
echo "Plot model: $PLOT_MODEL"
echo "========================================"

# -----------------------------------------------------------------------
# verify inputs
# -----------------------------------------------------------------------
for f in indicated.csv contraindicated.csv; do
  if [ ! -f "$INPUT/dataset/$f" ]; then
    echo "ERROR: $f not found in $INPUT"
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



# -----------------------------------------------------------------------
# Step 1: Structural similarity (ChEBI) + DrugBank
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "1" ]; then
    echo ""
    echo "Step 1: Computing structural similarity (ChEBI)..."
    sudo docker run --rm \
        $GPU_FLAG \
        $CUDA_DEVICE \
        --entrypoint python3 \
        -v $INPUT/dataset:/data \
        -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
        pharmalink-kg:latest /opt/airflow/dags/similarities/structural_similarity.py \
        --input-dir /data \
        --output-dir /data
    echo "similar.csv written to $INPUT/dataset"
fi


# -----------------------------------------------------------------------
# Step 1b: Disease similarity
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "1b" ]; then
    echo ""
    echo "Step 1b: Computing disease similarity..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $INPUT/dataset:/data \
        -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
        pharmalink-kg:latest /opt/airflow/dags/similarities/disease_similarity.py \
        --indicated-csv       /data/indicated.csv \
        --contraindicated-csv /data/contraindicated.csv \
        --output-dir          /data \
        $DISEASE_THRESHOLD \
        $OBO_URL \
        $OBO_FILE
    echo "disease_similar.csv written to $INPUT/dataset"
fi

# -----------------------------------------------------------------------
# Step 2: KGE recommender
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "2" ]; then
    if [ ! -f "$INPUT/dataset/similar.csv" ]; then
    echo "ERROR: similar.csv not found in $INPUT/dataset"
    echo "Run Step 1 first: bash standalone/run.sh --step 1"
    exit 1
    fi

    BENCHMARK_FLAG=""
    if [ "$BENCHMARK" == "true" ]; then
        BENCHMARK_FLAG="--benchmark"
        OUTPUT_DIR=$OUTPUT/benchmark
    fi

    SKIP_EXPERIMENTS_FLAG=""
    if [ "$SKIP_EXPERIMENTS" == "true" ]; then
        SKIP_EXPERIMENTS_FLAG="--skip-experiments"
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
    $MODEL \
    $BENCHMARK_FLAG \
    $SKIP_EXPERIMENTS_FLAG
fi

# -----------------------------------------------------------------------
# Step 3: Hetionet benchmark (optional)
# -----------------------------------------------------------------------
if [ "$BENCHMARK" == "true" ]; then
    OUTPUT_DIR=$OUTPUT/benchmark
else
    OUTPUT_DIR=$OUTPUT
fi
mkdir -p $OUTPUT_DIR

if [ "$STEP" == "all" ] || [ "$STEP" == "3" ]; then
    echo ""
    echo "Step 0: Building Hetionet benchmark CSVs..."
    sudo docker run --rm \
        --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/03_benchmark:/opt/airflow/dags/benchmark \
        pharmalink-kg:latest /opt/airflow/dags/benchmark/build_hetionet_csv.py \
        --output-dir /data
    echo "Hetionet CSVs written to $INPUT"
fi


# -----------------------------------------------------------------------
# Step 4: Plots
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "4" ]; then
    if [ "$BENCHMARK" == "true" ]; then
        PLOTS_INPUT_DIR="/output/benchmark/dataset"
        PLOTS_OUTPUT_DIR="/output/benchmark/plots"
    else
        PLOTS_INPUT_DIR="/output/dataset"
        PLOTS_OUTPUT_DIR="/output/plots"
    fi

    DIM_BARE="${EMBEDDING_DIM/--embedding-dim /}"
    EPOCHS_BARE="${EPOCHS/--epochs /}"
    if [ -z "$DIM_BARE" ] || [ -z "$EPOCHS_BARE" ]; then
        echo "Error: --embedding-dim and --epochs must be set (matching the step-2 run) to locate the tagged recommendation files." >&2
        exit 1
    fi
    RUN_TAG="dim${DIM_BARE}_ep${EPOCHS_BARE}"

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
# Summary
# -----------------------------------------------------------------------
echo ""
echo "Done. Results in $OUTPUT:"
ls -la $OUTPUT/