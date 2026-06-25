#!/bin/bash
set -e

# -----------------------------------------------------------------------
# 0. Paths
# -----------------------------------------------------------------------
PHARMALINK=$(dirname $(dirname $(realpath $0)))
INPUT=$PHARMALINK/standalone/input
OUTPUT=$PHARMALINK/standalone/output

mkdir -p $INPUT $OUTPUT

# -----------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------
# usage:
# bash standalone/run_pharmalink-kg.sh                            -- all steps, CPU
# bash standalone/run_pharmalink-kg.sh --step 1                      -- similarity only, CPU
# bash standalone/run_pharmalink-kg.sh --step 2                      -- KGE only, CPU
# bash standalone/run_pharmalink-kg.sh --step 1 --gpu 0              -- similarity, GPU 0
# bash standalone/run_pharmalink-kg.sh --step 2 --gpu 0,1            -- KGE, GPU 0 and 1
# bash standalone/run_pharmalink-kg.sh --from-medjsonify             -- all steps from MedJsonify
# bash standalone/run_pharmalink-kg.sh --from-medjsonify --step 2 --gpu 0  -- KGE only from MedJsonify with GPU
# bash standalone/run_pharmalink-kg.sh --step 2 --gpu 0 --quick --epochs 300     -- quick mode, GPU 0, step 2 only
# bash standalone/run_pharmalink-kg.sh --step 2 --epochs 200 --cv-k 3 --model ComplEx -- single model, 3-fold CV (30 min)

# tail -f $PHARMALINK/standalone/logs/$(ls -t $PHARMALINK/standalone/logs/ | head -1)

GPU_FLAG=""
CUDA_DEVICE=""
STEP="all"
FROM_MEDJSONIFY=0
NEXT_IS_GPU=0
NEXT_IS_STEP=0

for arg in "$@"; do
  if [ "$arg" == "--gpu" ]; then
    NEXT_IS_GPU=1
  elif [ "$arg" == "--step" ]; then
    NEXT_IS_STEP=1
  elif [ "$arg" == "--from-medjsonify" ]; then
    FROM_MEDJSONIFY=1
  elif [ "$NEXT_IS_GPU" == "1" ]; then
    GPU_FLAG="--runtime=nvidia"
    CUDA_DEVICE="-e CUDA_VISIBLE_DEVICES=$arg"
    NEXT_IS_GPU=0
  elif [ "$NEXT_IS_STEP" == "1" ]; then
    STEP=$arg
    NEXT_IS_STEP=0
  fi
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
  cp $MEDJSONIFY/04_database/output/indicated.csv $INPUT/
  cp $MEDJSONIFY/04_database/output/contraindicated.csv $INPUT/
  # copy similar.csv if it exists
  if [ -f "$MEDJSONIFY/04_database/output/similar.csv" ]; then
    cp $MEDJSONIFY/04_database/output/similar.csv $INPUT/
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

echo "========================================"
echo "pharmalink-kg pipeline"
echo "Date: $(date)"
echo "Step: $STEP"
echo "GPU: ${CUDA_DEVICE:-CPU}"
echo "Epochs: ${EPOCHS:-default}"
echo "CV-K: ${CV_K:-default}"
echo "Model: ${MODEL:-default}"
echo "Quick: ${QUICK:-no}"
echo "========================================"

# -----------------------------------------------------------------------
# verify inputs
# -----------------------------------------------------------------------
for f in indicated.csv contraindicated.csv; do
  if [ ! -f "$INPUT/$f" ]; then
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
sudo chmod -R 777 $INPUT
sudo chmod -R 777 $OUTPUT

# -----------------------------------------------------------------------
# Step 1: Structural similarity
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "1" ]; then
  echo ""
  echo "Step 1: Computing structural similarity..."
  sudo docker run --rm \
    $GPU_FLAG \
    $CUDA_DEVICE \
    --entrypoint python3 \
    -v $INPUT:/data \
    -v $PHARMALINK/01_similarities:/opt/airflow/dags/similarities \
    pharmalink-kg:latest /opt/airflow/dags/similarities/structural_similarity.py \
      --input-dir /data \
      --output-dir /data
  echo "similar.csv written to $INPUT"
fi

# -----------------------------------------------------------------------
# Step 2: KGE recommender
# -----------------------------------------------------------------------
if [ "$STEP" == "all" ] || [ "$STEP" == "2" ]; then
  if [ ! -f "$INPUT/similar.csv" ]; then
    echo "ERROR: similar.csv not found in $INPUT"
    echo "Run Step 1 first: bash standalone/run.sh --step 1"
    exit 1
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
      --output-dir /output
fi

# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------
echo ""
echo "Done. Results in $OUTPUT:"
ls -la $OUTPUT/