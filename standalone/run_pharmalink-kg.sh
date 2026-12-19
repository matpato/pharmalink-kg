#!/bin/bash
set -e

# =============================================================================
# run_pharmalink-kg.sh -- PharmaLink-KG pipeline (standalone, Docker)
#
# Steps, in the order they run with --step all:
#   0  benchmark inputs (Hetionet / PharmacotherapyDB / MeDIC)    needs --benchmark
#   1  similarities: drug structural (RDKit) + disease ontological (DO/ORDO/HP/MONDO)
#   2  KGE recommender: cross-validation, final model, recommendations
#   3  map drug/disease IDs to names on the recommendations
#   4  plots
#
# By name only (never part of --step all):
#   diag-dataset, diag-hetionet       epoch / embedding-dim sweeps (long)
#   kg-mapping, diagnose-disease-sim, find-doid-release, dedupe-drugs,
#   apply-id-map, denylist-recs, denylist-source
#                                     v2 audit and maintenance tools (were steps 0b-0h)
#
# v3 changes (Dec 2026): steps ordered by the work; plots moved to the end
# (were step 3), name mapping is step 3 (was 4), sweeps by name (were 5a/5b);
# pinned ontology files (--obo-file/--ordo-file/--hp-file/--mondo-file);
# --from-medjsonify archives the previous dataset instead of overwriting it.
# =============================================================================

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PHARMALINK=$(dirname $(dirname $(realpath $0)))
INPUT=$PHARMALINK/standalone/input
OUTPUT=$PHARMALINK/standalone/output
ONTOLOGIES=$PHARMALINK/standalone/ontologies
IMAGE=pharmalink-kg:latest
# Privileges (Dec 2026): sudo is no longer available to mpato on scratchy, but
# membership of the docker group is. $SUDO is set below: empty when docker works
# unprivileged, "sudo" otherwise, so this script runs either way. Because $SUDO is
# usually empty, the chmod calls cannot change root-owned files written by earlier
# sudo runs or by the container; they end in "|| true" so that set -e does not abort.
# Files the container writes are owned by root (uid 50000 in some runs): readable and
# deletable (the directories are 777), but not chmod-able. Previous version with
# unconditional sudo: run_pharmalink-kg.sh.bak_<date>.
SUDO=""
docker info >/dev/null 2>&1 || SUDO="sudo"

mkdir -p $INPUT $OUTPUT $ONTOLOGIES

# Directory structure:
#   $INPUT/dataset/   indicated.csv, contraindicated.csv (+ provenance, drugs.csv, diseases.csv,
#                     drugbank_vocabulary.csv); Step 1 adds drug_similar.csv, disease_similar.csv
#   $INPUT/archive/   previous datasets (moved here by --from-medjsonify)
#   $INPUT/benchmark/hetionet/hetionet_{indicated,symptomatic,compound_sim,disease_sim}.csv
#   $INPUT/benchmark/pharmacotherapydb/pharmacotherapydb_{dm,sym,compound_sim,disease_sim}.csv
#   $INPUT/benchmark/medic_{indicated,contraindicated,compound_sim,disease_sim}.csv
#   $ONTOLOGIES/      pinned ontology releases (e.g. doid_v2026-06-30.owl, ORDO_en_4.9.owl)

# =============================================================================
# USAGE
# =============================================================================
#
# New PharmaLinkDB release (archive the old dataset, copy the MedJsonify exports,
# similarities with pinned ontologies):
#   O=standalone/ontologies
#   bash standalone/run_pharmalink-kg.sh --from-medjsonify --step 1 \
#        --obo-file $O/doid_v2026-06-30.owl --ordo-file $O/ORDO_en_4.9.owl --hp-file $O/hp_v2026-06-23.owl
#
# Step 0, benchmarks:
#   bash standalone/run_pharmalink-kg.sh --step 0 --benchmark                     -- Hetionet CSVs
#   bash standalone/run_pharmalink-kg.sh --step 0 --benchmark pharmacotherapydb   -- split + pool
#   bash standalone/run_pharmalink-kg.sh --step 0 --benchmark medic
#
# Step 1, similarities:
#   bash standalone/run_pharmalink-kg.sh --step 1 --obo-file <doid.owl> --ordo-file <ORDO.owl> --hp-file <hp.owl>
#   bash standalone/run_pharmalink-kg.sh --step 1 --benchmark medic --obo-file <doid.owl> --mondo-file <mondo.owl> --hp-file <hp.owl>
#   bash standalone/run_pharmalink-kg.sh --step 1 --disease-threshold 0.7 --gpu 0
#   Ontology flags take a file on the host (mounted read-only) or a path inside the
#   container; without a flag the cache in standalone/ontologies is used.
#
# Eg. 
# bash standalone/run_pharmalink-kg.sh --step 1   --obo-file $O/doid_v2026-06-30.owl 
#    --ordo-file $O/ORDO_en_4.9.owl --hp-file $O/hp_v2026-06-23.owl
#
# Step 2, KGE:
#   bash standalone/run_pharmalink-kg.sh --step 2                                 -- CPU, default models
#   bash standalone/run_pharmalink-kg.sh --step 2 --gpu 0 --models RotatE TransE DistMult ComplEx RGCN \
#        --epochs 1200 --embedding-dim 64 --cv-k 5 --seed 1 --skip-experiments --veto-eval
#   bash standalone/run_pharmalink-kg.sh --step 2 --benchmark pharmacotherapydb
#   bash standalone/run_pharmalink-kg.sh --step 2 --quick --epochs 50             -- quick sanity check
#   bash standalone/run_pharmalink-kg.sh --step 2 --gpu 0 --loo --epochs 200      -- leave-one-out (GPU)
#   bash standalone/run_pharmalink-kg.sh --rebuild --step 2 --quick --epochs 50   -- rebuild the image first
#
# Step 3, names on the recommendations:
#   bash standalone/run_pharmalink-kg.sh --step 3 [--benchmark <name>] [--obo-file ...] [--ordo-file ...]
#
# Step 4, plots (--cv-k, --embedding-dim and --epochs must match the Step 2 run):
#   bash standalone/run_pharmalink-kg.sh --step 4 --cv-k 5 --embedding-dim 64 --epochs 1200
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-mode disease-batch ...
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-models RotatE --plot-mode summary ...
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-mode summary --n-diseases 10 --n-drugs-per-disease 5 ...
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-mode agreement --plot-models RotatE TransE DistMult RGCN ...
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-mode combined --drug DB00051 --disease CHEBI:41423 ...
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-mode boxplot --boxplot-csv cv_results_per_fold.csv ...
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-mode veto-agreement --plot-models RotatE DistMult ...
#   bash standalone/run_pharmalink-kg.sh --step 4 --plot-mode drug --drug CHEBI:5855 ...
#
# Everything (0 to 4):
#   bash standalone/run_pharmalink-kg.sh --step all --cv-k 5 --embedding-dim 64 --epochs 1200
#
# Monitoring a run:
#   tail -f $PHARMALINK/standalone/logs/$(ls -t $PHARMALINK/standalone/logs/ | head -1)
# =============================================================================

# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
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
CV_K_VALUE=""
SEED_FLAG=""
VETO_EVAL=true
MODEL=""
MODEL_ARGS=()
SKIP_EXPERIMENTS=false
LOO=false
DEGREE_STRATIFY_FLAG=""
DEGREE_THRESHOLD_FLAG=""
DISEASE_THRESHOLD=""
OBO_FILE_PATH=""
ORDO_FILE_PATH=""
HP_FILE_PATH=""
MONDO_FILE_PATH=""
PLOT_MODE=""
PLOT_MODEL=""
PLOT_MODELS=""
N_DISEASES=""
N_DRUGS_PER_DISEASE=""
DRUG=""
DISEASE=""
MIN_DRUGS=""
MAX_PLOTS=""
BOXPLOT_CSV=""

VALID_STEPS="all 0 1 2 3 4 diag-dataset diag-hetionet kg-mapping diagnose-disease-sim find-doid-release dedupe-drugs apply-id-map denylist-recs denylist-source"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)               GPU_FLAG="--runtime=nvidia"; CUDA_DEVICE="-e CUDA_VISIBLE_DEVICES=$2"; shift 2 ;;
        --step)              STEP="$2"; shift 2 ;;
        --from-medjsonify)   FROM_MEDJSONIFY=1; shift ;;
        --rebuild)           $SUDO docker rmi $IMAGE 2>/dev/null || true; shift ;;
        --loo)               LOO=true; shift ;;
        --benchmark)
            if [[ -n "$2" && "$2" != --* ]]; then BENCHMARK="$2"; shift 2
            else BENCHMARK="hetionet"; shift          # --benchmark alone = hetionet
            fi ;;
        --quick)             QUICK="--quick"; shift ;;
        --epochs)            EPOCHS_VALUE="$2"; EPOCHS="--epochs $2"; shift 2 ;;
        --embedding-dim)     EMBEDDING_DIM="--embedding-dim $2"; shift 2 ;;
        --seed)              SEED_FLAG="--seed $2"; shift 2 ;;
        --cv-k)              CV_K_VALUE="$2"; CV_K="--cv-k $2"; shift 2 ;;
        --models)
            shift; MODEL_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do MODEL_ARGS+=("$1"); shift; done
            MODEL="--models ${MODEL_ARGS[*]}" ;;
        --skip-experiments)  SKIP_EXPERIMENTS=true; shift ;;
        --degree-stratify)   DEGREE_STRATIFY_FLAG="--degree-stratify"; shift ;;
        --degree-threshold)  DEGREE_THRESHOLD_FLAG="--degree-threshold $2"; shift 2 ;;
        --veto-eval)         VETO_EVAL=true; shift ;;
        --disease-threshold) DISEASE_THRESHOLD="--threshold $2"; shift 2 ;;
        --obo-file)          OBO_FILE_PATH="$2"; shift 2 ;;
        --ordo-file)         ORDO_FILE_PATH="$2"; shift 2 ;;
        --hp-file)           HP_FILE_PATH="$2"; shift 2 ;;
        --mondo-file)        MONDO_FILE_PATH="$2"; shift 2 ;;
        --obo-url|--ontology-ordo-url)
            echo "ERROR: $1 is no longer supported (live downloads are not reproducible)."
            echo "Download the release into standalone/ontologies and pass it with --obo-file / --ordo-file."
            exit 1 ;;
        --plot-mode)         PLOT_MODE="$2"; shift 2 ;;
        --plot-models)
            shift; PLOT_MODEL_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do PLOT_MODEL_ARGS+=("$1"); shift; done
            PLOT_MODELS="${PLOT_MODEL_ARGS[*]}" ;;
        --boxplot-csv)       BOXPLOT_CSV="$2"; shift 2 ;;
        --n-diseases)        N_DISEASES="--n-diseases $2"; shift 2 ;;
        --n-drugs-per-disease) N_DRUGS_PER_DISEASE="--n-drugs-per-disease $2"; shift 2 ;;
        --drug)
            shift; DRUG_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do DRUG_ARGS+=("$1"); shift; done
            DRUG="--drug ${DRUG_ARGS[*]}" ;;
        --disease)
            shift; DISEASE_ARGS=()
            while [[ $# -gt 0 && "$1" != --* ]]; do DISEASE_ARGS+=("$1"); shift; done
            DISEASE="--disease ${DISEASE_ARGS[*]}" ;;
        --min-drugs)         MIN_DRUGS="--min-drugs $2"; shift 2 ;;
        --max-plots)         MAX_PLOTS="--max-plots $2"; shift 2 ;;
        *)                   echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [[ " $VALID_STEPS " != *" $STEP "* ]]; then
    echo "Unknown step '$STEP'. Valid: $VALID_STEPS"
    echo "(Renamed in Dec 2026: old 3 = plots -> 4; old 4 = names -> 3; 5a/5b -> diag-dataset/diag-hetionet;"
    echo " 0b..0h -> kg-mapping, diagnose-disease-sim, find-doid-release, dedupe-drugs, apply-id-map,"
    echo " denylist-recs, denylist-source.)"
    exit 1
fi

# run_step NAME: true if NAME was asked for; --step all covers the numbered steps 0-4 only
run_step() {
    [ "$STEP" == "$1" ] || { [ "$STEP" == "all" ] && [[ "$1" =~ ^[0-4]$ ]]; }
}

# -----------------------------------------------------------------------------
# Logging (everything below goes to the screen and to the log file)
# -----------------------------------------------------------------------------
LOG_DIR=$PHARMALINK/standalone/logs
mkdir -p $LOG_DIR
LOG_FILE=$LOG_DIR/run_$(date +%Y%m%d_%H%M%S).log
echo "Logging to $LOG_FILE"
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

# -----------------------------------------------------------------------------
# Pinned ontology files (Steps 1 and 3)
#   A file on the host is mounted read-only at /pinned/<name>; any other value is
#   taken as a path inside the container. Default: the cache in $ONTOLOGIES,
#   mounted at /data/ontologies. disease_similar.meta.json records the files
#   actually used, with their SHA-256.
# -----------------------------------------------------------------------------
ONTO_MOUNTS=""
pin_ontology() {   # pin_ontology VAR PATH  ->  VAR = the path inside the container
    local var="$1" path="$2" name
    if [ -f "$path" ]; then
        name=$(basename "$path")
        ONTO_MOUNTS="$ONTO_MOUNTS -v $(realpath "$path"):/pinned/$name:ro"
        printf -v "$var" '%s' "/pinned/$name"
    else
        printf -v "$var" '%s' "$path"
    fi
}
pin_ontology DO_IN    "${OBO_FILE_PATH:-/data/ontologies/doid.owl}"
pin_ontology ORDO_IN  "${ORDO_FILE_PATH:-/data/ontologies/ordo_orphanet.owl}"
pin_ontology HP_IN    "${HP_FILE_PATH:-/data/ontologies/hp.obo}"
pin_ontology MONDO_IN "${MONDO_FILE_PATH:-/data/ontologies/mondo.owl}"
DISEASE_ONTOLOGY_ARGS="--obo-file $DO_IN --ordo-file $ORDO_IN --hp-file $HP_IN --mondo-file $MONDO_IN"

echo "========================================"
echo "pharmalink-kg pipeline"
echo "Date: $(date)"
echo "Step: $STEP"
echo "GPU: ${CUDA_DEVICE:-CPU}"
echo "Epochs: ${EPOCHS/--epochs /}"
echo "Embedding dim: ${EMBEDDING_DIM/--embedding-dim /}"
echo "CV-K: ${CV_K_VALUE:-default}"
echo "LOO: $LOO"
echo "Models: ${MODEL/--models /}"
echo "Quick: ${QUICK:-no}"
echo "Benchmark: ${BENCHMARK:-none}"
echo "Ontologies: DO=${OBO_FILE_PATH:-cache} ORDO=${ORDO_FILE_PATH:-cache} HP=${HP_FILE_PATH:-cache} MONDO=${MONDO_FILE_PATH:-cache}"
echo "Plot mode: $PLOT_MODE"
echo "Git commit: $(git -C $PHARMALINK rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "========================================"

# -----------------------------------------------------------------------------
# Optional: copy a new release from MedJsonify (the previous dataset is archived)
# -----------------------------------------------------------------------------
if [ "$FROM_MEDJSONIFY" == "1" ]; then
    MEDJSONIFY=$(realpath $PHARMALINK/../MedJsonify 2>/dev/null || echo "$(dirname $PHARMALINK)/MedJsonify")
    SRC=$MEDJSONIFY/database/output
    echo "Using MedJsonify at $MEDJSONIFY"
    for f in indicated.csv contraindicated.csv; do
        [ -f "$SRC/$f" ] || { echo "ERROR: $SRC/$f not found: run the MedJsonify pipeline first"; exit 1; }
    done
    if [ -d "$INPUT/dataset" ] && [ -n "$(ls -A $INPUT/dataset 2>/dev/null)" ]; then
        ARCHIVE=$INPUT/archive/dataset_$(date +%Y%m%d_%H%M%S)
        mkdir -p $INPUT/archive
        $SUDO mv $INPUT/dataset $ARCHIVE
        echo "Previous dataset archived to $ARCHIVE"
    fi
    mkdir -p $INPUT/dataset
    echo "Copying from $SRC:"
    for f in indicated.csv contraindicated.csv indicated_provenance.csv contraindicated_provenance.csv drugs.csv diseases.csv; do
        if [ -f "$SRC/$f" ]; then cp "$SRC/$f" $INPUT/dataset/; echo "  $f ($(wc -l < "$SRC/$f") lines)"; fi
    done
    # the DrugBank vocabulary NER used; similarity files are computed in Step 1, never copied
    cp "$MEDJSONIFY/NER/data/drugbank_vocabulary.csv" $INPUT/dataset/
    echo "  drugbank_vocabulary.csv"
    sha256sum $INPUT/dataset/*.csv > $INPUT/dataset/SHA256SUMS
fi

# -----------------------------------------------------------------------------
# Checks, image, permissions
# -----------------------------------------------------------------------------
if [ -z "$BENCHMARK" ] && { run_step 1 || run_step 2; }; then
    for f in indicated.csv contraindicated.csv; do
        if [ ! -f "$INPUT/dataset/$f" ]; then
            echo "ERROR: $f not found in $INPUT/dataset"
            echo "Run with --from-medjsonify, or place indicated.csv and contraindicated.csv in $INPUT/dataset"
            exit 1
        fi
    done
fi

if ! $SUDO docker image inspect $IMAGE &>/dev/null; then
    echo "Building $IMAGE ..."
    $SUDO docker build -t $IMAGE $PHARMALINK
else
    echo "Image $IMAGE already exists -- skipping build"
fi

#$SUDO chmod -R 755 $PHARMALINK/similarities $PHARMALINK/kge $PHARMALINK/benchmark $PHARMALINK/plots
#$SUDO chmod -R 777 $INPUT $OUTPUT $ONTOLOGIES
$SUDO chmod -R 755 $PHARMALINK/similarities $PHARMALINK/kge $PHARMALINK/benchmark $PHARMALINK/plots 2>/dev/null || true
$SUDO chmod -R 777 $INPUT $OUTPUT $ONTOLOGIES 2>/dev/null || true

if [ -n "$BENCHMARK" ]; then
    RECS_DIR="$OUTPUT/benchmark/$BENCHMARK"
else
    RECS_DIR="$OUTPUT/dataset"
fi


# =============================================================================
# Step 0: benchmark inputs (Hetionet / PharmacotherapyDB / MeDIC)
# =============================================================================
if run_step 0; then
    if [ "$BENCHMARK" == "hetionet" ]; then
        echo ""
        echo "Step 0: Building Hetionet benchmark CSVs..."
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data \
            -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark \
            $IMAGE /opt/airflow/dags/benchmark/build_hetionet_csv.py \
            --output-dir /data/benchmark/hetionet
        echo "Hetionet CSVs written to $INPUT/benchmark/hetionet"

    elif [ "$BENCHMARK" == "pharmacotherapydb" ]; then
        echo ""
        echo "Step 0: Building PharmacotherapyDB benchmark CSVs..."
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data \
            -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark \
            $IMAGE /opt/airflow/dags/benchmark/build_pharmacotherapydb_csv.py \
            --input-dir /data/benchmark \
            --indications-filename pharmacotherapydb_indications.tsv \
            --output-dir /data/benchmark
        echo "PharmacotherapyDB CSVs written to $INPUT/benchmark"

    elif [ "$BENCHMARK" == "medic" ]; then
        # Raw MeDIC files in $INPUT/benchmark/medic/. Built in a work folder, IDs converted
        # (DOID/MONDO/HP/CHEBI -> colon form), then installed; previous files archived.
        B="$INPUT/benchmark/medic"; S="$INPUT/benchmark/medic_step0"
        mkdir -p "$S/canon"; $SUDO rm -rf "$S"/*; mkdir -p "$S/canon"; chmod -R 777 "$S"
        echo ""
        echo "Step 0: Building MeDIC benchmark CSVs..."
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark \
            $IMAGE /opt/airflow/dags/benchmark/build_medic_csv.py \
            --indications-csv "/data/benchmark/medic/Indications List.csv" \
            --contraindications-csv "/data/benchmark/medic/Contraindications List.csv" \
            --diseases-csv "/data/benchmark/medic/Diseases List.csv" \
            --medic-drug-csv "/data/benchmark/medic/MeDIC Drug List.csv" \
            --output-dir /data/benchmark/medic_step0 \
            || { echo "ERROR: build_medic_csv failed"; exit 1; }
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data -v $PHARMALINK/benchmark:/opt/airflow/dags/benchmark:ro \
            $IMAGE /opt/airflow/dags/benchmark/canonicalize_ids.py --output-dir /data/benchmark/medic_step0/canon \
            /data/benchmark/medic_step0/medic_indicated.csv /data/benchmark/medic_step0/medic_contraindicated.csv \
            || { echo "ERROR: canonicalize_ids failed"; exit 1; }
        A="$INPUT/archive/medic_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$A"
        cp -p "$B"/medic_indicated.csv "$B"/medic_contraindicated.csv "$A"/ 2>/dev/null
        $SUDO cp "$S"/canon/medic_indicated.csv "$S"/canon/medic_contraindicated.csv "$B"/
        $SUDO chown -R $(id -u):$(id -g) "$B" "$S" "$A"
        echo "MeDIC clinical files installed in $B (previous in $A). Run Step 1 next: the similarity files depend on them."

    else
        echo ""
        echo "Step 0: no benchmark selected, nothing to build."
    fi
fi


# =============================================================================
# Step 1: similarities
#   drug-drug: RDKit Tanimoto on the largest carbon-containing fragment (drugs_similarity.py)
#   disease-disease: Jaccard over ancestors in each disease's own ontology (disease_similarity.py)
# =============================================================================
if run_step 1; then
    if [ "$BENCHMARK" == "hetionet" ]; then
        echo ""
        echo "Step 1: skipped -- Hetionet compound/disease similarity comes from Hetionet itself (Step 0)."

    elif [ "$BENCHMARK" == "pharmacotherapydb" ]; then
        # Disabled (W1, Oct 2026): PharmacotherapyDB has no contraindication relation, and its
        # similarity files in $INPUT/benchmark/pharmacotherapydb/ are fixed, verified inputs.
        echo ""
        echo "Step 1: skipped for PharmacotherapyDB -- use the existing similarity files."

    
    elif [ "$BENCHMARK" == "medic" ]; then
        B="$INPUT/benchmark/medic"; S="$INPUT/benchmark/medic_step1"
        mkdir -p "$S"; $SUDO rm -f "$S"/*; chmod 777 "$S"
        echo ""
        echo "Step 1: MeDIC drug similarity (from its own SMILES)..."
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data -v $PHARMALINK/similarities:/opt/airflow/dags/similarities \
            $IMAGE /opt/airflow/dags/similarities/build_medic_drug_similarity.py \
            --medic-drug-csv "/data/benchmark/medic/MeDIC Drug List.csv" \
            --indicated-csv /data/benchmark/medic/medic_indicated.csv \
            --contraindicated-csv /data/benchmark/medic/medic_contraindicated.csv \
            --output-dir /data/benchmark/medic_step1 --threshold 0.7 \
            --exclude-structure "DB00103=MeDIC SMILES is eliglustat tartrate; agalsidase beta is an enzyme" \
            || { echo "ERROR: MeDIC drug similarity failed"; exit 1; }
        echo ""
        echo "Step 1: MeDIC disease similarity (DO/ORDO/HP/MONDO)..."
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data -v $ONTOLOGIES:/data/ontologies $ONTO_MOUNTS \
            -v $PHARMALINK/similarities:/opt/airflow/dags/similarities \
            $IMAGE /opt/airflow/dags/similarities/disease_similarity.py \
            --indicated-csv /data/benchmark/medic/medic_indicated.csv \
            --contraindicated-csv /data/benchmark/medic/medic_contraindicated.csv \
            --output-dir /data/benchmark/medic_step1 \
            $DISEASE_THRESHOLD $DISEASE_ONTOLOGY_ARGS \
            || { echo "ERROR: MeDIC disease similarity failed"; exit 1; }
        # keep the previous files, then install the new ones under the names the KGE loader reads
        A="$INPUT/archive/medic_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$A"
        cp -p "$B"/medic_compound_sim* "$B"/medic_disease_sim* "$A"/ 2>/dev/null
        $SUDO cp "$S"/medic_compound_sim.csv "$S"/medic_compound_sim_scores.csv "$S"/medic_compound_sim.meta.json "$B"/
        $SUDO cp "$S"/disease_similar.csv "$B"/medic_disease_sim.csv
        [ -f "$S"/disease_similar.meta.json ] && $SUDO cp "$S"/disease_similar.meta.json "$B"/medic_disease_sim.meta.json
        $SUDO chown -R $(id -u):$(id -g) "$B" "$S" "$A"
        {
            echo "date: $(date -Iseconds)"
            echo "image: $($SUDO docker image inspect $IMAGE --format '{{.Id}}')"
            echo "ontologies: DO=$DO_IN ORDO=$ORDO_IN HP=$HP_IN MONDO=$MONDO_IN"
            echo "host files: DO=${OBO_FILE_PATH:-cache} ORDO=${ORDO_FILE_PATH:-cache} HP=${HP_FILE_PATH:-cache} MONDO=${MONDO_FILE_PATH:-cache}"
            echo "scripts (sha256):"
            sha256sum $PHARMALINK/similarities/{build_medic_drug_similarity,drugs_similarity,disease_similarity,pharmalink_ids}.py \
                | sed "s#$PHARMALINK/##; s/^/  /"
        } > "$B/medic_step1_run_info.txt"
        echo "MeDIC similarities installed in $B (previous files in $A; run info: medic_step1_run_info.txt)"
        

    else
        SIM_DIR="$INPUT/dataset"
        if [ ! -f "$SIM_DIR/drugbank_vocabulary.csv" ]; then
            echo "ERROR: $SIM_DIR/drugbank_vocabulary.csv not found (copied by --from-medjsonify)"
            exit 1
        fi
        echo ""
        echo "Step 1: drug and disease similarity for PharmaLinkDB (thresholds 0.7)..."
        chmod 777 "$SIM_DIR"
        $SUDO docker run --rm $GPU_FLAG $CUDA_DEVICE --entrypoint bash \
            -v $SIM_DIR:/data \
            -v $ONTOLOGIES:/data/ontologies $ONTO_MOUNTS \
            -v $PHARMALINK/similarities:/opt/airflow/dags/similarities \
            $IMAGE -c "
                python3 /opt/airflow/dags/similarities/drugs_similarity.py \
                    --input-dir /data \
                    --output-dir /data \
                    --drugbank-vocab-csv /data/drugbank_vocabulary.csv \
                && python3 /opt/airflow/dags/similarities/disease_similarity.py \
                    --indicated-csv       /data/indicated.csv \
                    --contraindicated-csv /data/contraindicated.csv \
                    --output-dir          /data \
                    $DISEASE_THRESHOLD $DISEASE_ONTOLOGY_ARGS
            "
        $SUDO chown -R $(id -u):$(id -g) "$SIM_DIR"
        {
            echo "date: $(date -Iseconds)"
            echo "image: $($SUDO docker image inspect $IMAGE --format '{{.Id}}')"
            echo "git: $(git -C $PHARMALINK rev-parse HEAD 2>/dev/null || echo unknown)"
            echo "ontologies: DO=$DO_IN ORDO=$ORDO_IN HP=$HP_IN MONDO=$MONDO_IN"
            echo "host files: DO=${OBO_FILE_PATH:-cache} ORDO=${ORDO_FILE_PATH:-cache} HP=${HP_FILE_PATH:-cache} MONDO=${MONDO_FILE_PATH:-cache}"
        } > "$SIM_DIR/step1_run_info.txt"
        echo "drug_similar.csv and disease_similar.csv written to $SIM_DIR (run info: step1_run_info.txt)"
    fi
fi


# =============================================================================
# Step 2: KGE recommender
# =============================================================================
if run_step 2; then
    if [ -z "$BENCHMARK" ] && [ ! -f "$INPUT/dataset/drug_similar.csv" ]; then
        echo "ERROR: drug_similar.csv not found in $INPUT/dataset -- run Step 1 first"
        exit 1
    fi

    BENCHMARK_FLAG=""
    [ -n "$BENCHMARK" ] && BENCHMARK_FLAG="--benchmark $BENCHMARK"
    VETO_EVAL_FLAG=""
    [ "$VETO_EVAL" == "true" ] && VETO_EVAL_FLAG="--veto-eval"
    LOO_FLAG=""
    [ "$LOO" == "true" ] && LOO_FLAG="--loo"
    SKIP_EXPERIMENTS_FLAG=""
    [ "$SKIP_EXPERIMENTS" == "true" ] && SKIP_EXPERIMENTS_FLAG="--skip-experiments"
    ENV_PASS=()
    for v in $(compgen -e | grep -E '^(PHARMALINK_[A-Z_]+|CUBLAS_WORKSPACE_CONFIG)$'); do
        ENV_PASS+=(-e "$v=${!v}")
    done

    echo ""
    echo "Step 2: Training KGE recommender..."
    $SUDO docker run --rm "${ENV_PASS[@]}" $GPU_FLAG $CUDA_DEVICE --entrypoint python3 \
        -e PYTHONUNBUFFERED=1 \
        -v $INPUT:/data \
        -v $OUTPUT:/output \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        $IMAGE /opt/airflow/dags/kge/kge_recommender.py \
        --input-dir /data \
        --output-dir /output \
        $QUICK $EPOCHS $EMBEDDING_DIM $CV_K $SEED_FLAG $MODEL $BENCHMARK_FLAG \
        $LOO_FLAG $SKIP_EXPERIMENTS_FLAG $DEGREE_STRATIFY_FLAG $DEGREE_THRESHOLD_FLAG $VETO_EVAL_FLAG
fi


# =============================================================================
# Step 3: map drug and disease IDs to names on the recommendations
# =============================================================================
if run_step 3; then
    echo ""
    echo "Step 3: Mapping IDs to names on the recommendations (local files, offline)..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $OUTPUT:/output \
        -v $INPUT:/data \
        -v $ONTOLOGIES:/data/ontologies $ONTO_MOUNTS \
        -v $PHARMALINK/maps_id:/opt/airflow/dags/ids \
        $IMAGE /opt/airflow/dags/ids/map_ids_to_names.py \
        --drugbank-vocab-csv /data/dataset/drugbank_vocabulary.csv \
        --mode local \
        --ontology-dir /data/ontologies \
        --ordo-owl-cache $ORDO_IN \
        --doid-owl-cache $DO_IN \
        --input-dir "/output/${RECS_DIR#$OUTPUT/}" \
        --output-dir "/output/${RECS_DIR#$OUTPUT/}_named"
    echo "Name-mapped recommendations written to ${RECS_DIR}_named"
fi


# =============================================================================
# Step 4: plots (last: they read the Step 2 output)
# =============================================================================
if run_step 4; then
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
        echo "Error: --embedding-dim, --epochs and --cv-k must all be set (as in the Step 2 run) to find the recommendation files." >&2
        exit 1
    fi
    RUN_TAG="k${CV_K_VALUE}_dim${DIM_BARE}_ep${EPOCHS_BARE}"
    echo ""
    echo "Step 4: Plots ($PLOT_MODE, $RUN_TAG)..."

    if [ "$PLOT_MODE" == "agreement" ]; then
        if [ -n "$PLOT_MODELS" ]; then
            MODELS_LIST=($PLOT_MODELS)
        elif [ ${#MODEL_ARGS[@]} -gt 0 ]; then
            MODELS_LIST=("${MODEL_ARGS[@]}")
        else
            echo "Error: --plot-mode agreement needs --plot-models (or --models)." >&2
            exit 1
        fi
        CSV_ARGS=()
        for m in "${MODELS_LIST[@]}"; do
            CSV_ARGS+=("${PLOTS_INPUT_DIR}/kge_recommendations_${m}_${RUN_TAG}.csv")
        done
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data -v $OUTPUT:/output \
            -v $PHARMALINK/plots:/opt/airflow/dags/plots \
            $IMAGE /opt/airflow/dags/plots/plots.py \
            --csv "${CSV_ARGS[@]}" \
            --model-names "${MODELS_LIST[@]}" \
            --mode agreement \
            --output-dir "$PLOTS_OUTPUT_DIR"

    elif [ "$PLOT_MODE" == "boxplot" ]; then
        if [ -z "$BOXPLOT_CSV" ]; then
            echo "Error: --plot-mode boxplot needs --boxplot-csv <file> (in $PLOTS_INPUT_DIR)." >&2
            exit 1
        fi
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data -v $OUTPUT:/output \
            -v $PHARMALINK/plots:/opt/airflow/dags/plots \
            $IMAGE /opt/airflow/dags/plots/plots.py \
            --csv "${PLOTS_INPUT_DIR}/${BOXPLOT_CSV}" \
            --mode boxplot \
            --output-dir "$PLOTS_OUTPUT_DIR"

    else
        if [ -n "$PLOT_MODELS" ]; then
            MODELS_TO_RUN=($PLOT_MODELS)
        else
            MODELS_TO_RUN=("$PLOT_MODEL")
        fi
        CSV_ARGS=()
        for m in "${MODELS_TO_RUN[@]}"; do
            CSV_ARGS+=("${PLOTS_INPUT_DIR}/kge_recommendations_${m}_${RUN_TAG}.csv")
        done
        $SUDO docker run --rm --entrypoint python3 \
            -v $INPUT:/data -v $OUTPUT:/output \
            -v $PHARMALINK/plots:/opt/airflow/dags/plots \
            $IMAGE /opt/airflow/dags/plots/plots.py \
            --csv "${CSV_ARGS[@]}" \
            --model-names "${MODELS_TO_RUN[@]}" \
            --mode $PLOT_MODE \
            $DRUG $DISEASE $MIN_DRUGS $MAX_PLOTS $N_DISEASES $N_DRUGS_PER_DISEASE \
            --output-dir "$PLOTS_OUTPUT_DIR"
    fi
fi


# =============================================================================
# By name only: diagnostic sweeps (epoch / embedding-dim sensitivity; long)
# =============================================================================
if run_step diag-dataset; then
    if [ -n "$BENCHMARK" ]; then
        DIAGNOSTIC_INPUT_DIR="$INPUT/benchmark/$BENCHMARK"
    else
        DIAGNOSTIC_INPUT_DIR="$INPUT/dataset"
    fi
    mkdir -p "$OUTPUT/diagnostic/dataset"
    $SUDO chmod -R 777 "$OUTPUT/diagnostic/dataset" 2>/dev/null || true
    echo ""
    echo "diag-dataset: epoch / embedding-dim sweep..."
    $SUDO docker run --rm --entrypoint /bin/bash \
        -v "$DIAGNOSTIC_INPUT_DIR":/data \
        -v $OUTPUT/diagnostic/dataset:/output/diagnostic/dataset \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        $IMAGE \
        -c "pip install 'pandas==2.2.0' --quiet --no-deps && \
            python3 /opt/airflow/dags/kge/diagnostic.py \
            --input-dir /data \
            --output-dir /output/diagnostic/dataset \
            --models ComplEx RotatE TransE DistMult RGCN \
            --epochs 600 800 1200 1500 \
            --dims 64 128 256"
fi

if run_step diag-hetionet; then
    mkdir -p "$OUTPUT/diagnostic/hetionet"
    $SUDO chmod -R 777 "$OUTPUT/diagnostic/hetionet" 2>/dev/null || true
    echo ""
    echo "diag-hetionet: epoch / embedding-dim sweep on Hetionet..."
    $SUDO docker run --rm --entrypoint /bin/bash \
        -v "$INPUT/benchmark/hetionet":/data \
        -v $OUTPUT/diagnostic/hetionet:/output/diagnostic \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        $IMAGE \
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


# =============================================================================
# By name only: v2 audit and maintenance tools (were steps 0b-0h)
# =============================================================================
if run_step kg-mapping; then                      # was 0b
    echo ""
    echo "kg-mapping: ID -> name datasets (drug-disease + drug similarity)..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        -v $PHARMALINK/similarities:/opt/airflow/dags/similarities \
        -e SIMILARITIES_DIR=/opt/airflow/dags/similarities \
        $IMAGE /opt/airflow/dags/kge/build_kg_mapping.py \
        --dataset-dir /data/dataset \
        --drug-similar-csv /data/dataset/drug_similar.csv \
        --disease-similar-csv /data/dataset/disease_similar.csv \
        --drugbank-vocab-csv /data/dataset/drugbank_vocabulary.csv \
        --output-dir /data/dataset/
fi

if run_step diagnose-disease-sim; then            # was 0c
    echo ""
    echo "diagnose-disease-sim: disease similarity coverage report..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        -v $PHARMALINK/similarities:/opt/airflow/dags/similarities \
        -e SIMILARITIES_DIR=/opt/airflow/dags/similarities \
        $IMAGE /opt/airflow/dags/kge/diagnose_disease_similarity.py \
        --indicated-csv       /data/dataset/indicated.csv \
        --contraindicated-csv /data/dataset/contraindicated.csv \
        --disease-similar-csv /data/dataset/disease_similar.csv \
        --output-dir          /data/dataset
fi

if run_step find-doid-release; then               # was 0d
    echo ""
    echo "find-doid-release: DO release matching an old disease_similar.csv..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        -v $PHARMALINK/similarities:/opt/airflow/dags/similarities \
        $IMAGE /opt/airflow/dags/kge/find_matching_doid_release.py \
        --indicated-csv             /data/dataset/indicated.csv \
        --contraindicated-csv       /data/dataset/contraindicated.csv \
        --obo-release-dir           /data/doid_releases \
        --old-diagnostic-csv        /data/dataset/disease_similarity_diagnostic_old.csv \
        --disease-similarity-script /opt/airflow/dags/similarities/disease_similarity.py \
        --output-dir                /data/release_search
    echo "Results written to $INPUT/release_search"
fi

if run_step dedupe-drugs; then                    # was 0e
    echo ""
    echo "dedupe-drugs: duplicate drug identities in drug_similar.csv..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        -e SIMILARITIES_DIR=/opt/airflow/dags/similarities \
        $IMAGE /opt/airflow/dags/kge/dedupe_drug_identities.py \
        --drug-similar-csv /data/dataset/drug_similar.csv \
        --output-dir       /data/dataset
fi

if run_step apply-id-map; then                    # was 0f
    echo ""
    echo "apply-id-map: canonical drug IDs in indicated/contraindicated..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $INPUT:/data \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        $IMAGE /opt/airflow/dags/kge/apply_canonical_id_map.py \
        --canonical-id-map    /data/dataset/canonical_id_map.csv \
        --indicated-csv       /data/dataset/indicated.csv \
        --contraindicated-csv /data/dataset/contraindicated.csv \
        --output-dir          /data/dataset
fi

if run_step denylist-recs; then                   # was 0g
    echo ""
    echo "denylist-recs: remove denylisted rows from the named recommendations..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $OUTPUT:/output \
        -v $INPUT:/data \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        $IMAGE /opt/airflow/dags/kge/remove_denylisted_rows.py \
        --pattern "kge_recommendations_*.csv" \
        --drug-col drug --disease-col disease \
        --input-dir  "/output/${RECS_DIR#$OUTPUT/}_named" \
        --output-dir "/output/${RECS_DIR#$OUTPUT/}_named"
        # add --dry-run above to check the counts first
fi

if run_step denylist-source; then                 # was 0h
    echo ""
    echo "denylist-source: remove denylisted rows from indicated/contraindicated..."
    $SUDO docker run --rm --entrypoint python3 \
        -v $OUTPUT:/output \
        -v $INPUT:/data \
        -v $PHARMALINK/kge:/opt/airflow/dags/kge \
        $IMAGE /opt/airflow/dags/kge/remove_denylisted_rows.py \
        --pattern "indicated.csv,contraindicated.csv" \
        --drug-col drug --disease-col disease \
        --input-dir  /data/dataset \
        --output-dir /data/dataset
        # add --dry-run above to check the counts first
fi


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo ""
echo "Done. Results in $OUTPUT:"
ls -la $OUTPUT/