#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"
RESULT_DIR="$HOME/experiments/results/real_dataset"
METHODS=(
    "cudf"
    "phj_tr"
    "tcudb"
    "gjp"
)

# -------------------------------------------------------------------
# Execution function
# Usage: run_benchmark "folder_name" "Prefix" "dataset" "dataset_path"
# -------------------------------------------------------------------
run_benchmark() {
    local SUB_DIR="$1"         # Output sub-folder name, ex: MovieLens
    local DATASET_ARG="$2"     # Argument for --dataset= option
    local DATASET_PATH="$3"    # Dataset binary file path
    local TIMES="$4"           # Number of times to run (optional)

    local OUTPUT_DIR="$RESULT_DIR/$SUB_DIR"
    if [ ! -d "$OUTPUT_DIR" ]; then
        mkdir -p "$OUTPUT_DIR"
    fi

    for METHOD in "${METHODS[@]}"; do
        method_command join_project "$METHOD" || exit 1
        local OUTPUT_FILE="${OUTPUT_DIR}/${METHOD}.out"

        if [ -f "${OUTPUT_FILE}" ]; then
            echo "Removing existing output file: ${OUTPUT_FILE}"
            rm "${OUTPUT_FILE}"
        fi

        echo "Running ${METHOD} -> Saving to ${OUTPUT_FILE}"
        "${COMMAND[@]}" --t="${TIMES}" --dataset="${DATASET_ARG}" --path="${DATASET_PATH}" \
            >> "${OUTPUT_FILE}" 2>&1
    done
    echo ""
}


if [ ! -d "$RESULT_DIR" ]; then
    mkdir -p "$RESULT_DIR"
fi

REPEAT_TIMES=10

# ==============================================================================
# Fig. 8: join-project latency on 12 real-world datasets
# ==============================================================================
# MovieLens dataset (movielens2: R(x,y) = (movieId, userId) on MovieLens-1M)
echo "Running MovieLens datasets..."
MOVIELEN_M_VER=1
MOVIELEN_PATH="$HOME/datasets/MovieLens_${MOVIELEN_M_VER}M/ml-${MOVIELEN_M_VER}m_bin"
run_benchmark "MovieLens2" "movielens2" "$MOVIELEN_PATH" $REPEAT_TIMES 

# HetRec dataset
echo "Running HetRec dataset..."
HETREC_PATH="$HOME/datasets/HetRec/hetrec2011-delicious-2k_bin"
run_benchmark "HetRec" "hetrec" "$HETREC_PATH" $REPEAT_TIMES 

# Slashdot dataset
echo "Running Slashdot dataset..."
SLASHDOT_ORIGINAL_PATH="$HOME/datasets/Slashdot/Slashdot0902_bin"
run_benchmark "Slashdot" "slashdot" "$SLASHDOT_ORIGINAL_PATH" $REPEAT_TIMES 

# Amazon dataset
echo "Running Amazon dataset..."
AMAZON_EDGE_ORIGINAL_PATH="$HOME/datasets/Amazon/amazon0302_bin"
run_benchmark "Amazon" "amazon_edges" "$AMAZON_EDGE_ORIGINAL_PATH" $REPEAT_TIMES 

# roadNet dataset
echo "Running roadNet dataset..."
ROADNET_PATH="$HOME/datasets/roadNet/roadnet_pa_processed_bin"
run_benchmark "roadNet" "roadNet" "$ROADNET_PATH" $REPEAT_TIMES 

# DBLP dataset
echo "Running DBLP dataset..."
DBLP_2020_PATH="$HOME/datasets/DBLP/dblp_processed_2020_bin"
run_benchmark "DBLP" "dblp" "$DBLP_2020_PATH" $REPEAT_TIMES 

# Enron email dataaset
echo "Running Enron email dataset..."
ENRON_PATH="$HOME/datasets/Enron/email-Enron_bin"
run_benchmark "Enron" "enron" "$ENRON_PATH" $REPEAT_TIMES 

# Protein dataset
echo "Running Protein dataset..."
PROTEIN_PATH="$HOME/datasets/Protein/Protein_bin"
run_benchmark "Protein" "protein" "$PROTEIN_PATH" $REPEAT_TIMES 

# Words dataset
echo "Running Words dataset..."
WORDS_NIPS_PATH="$HOME/datasets/Words/docword_nips_bin"
run_benchmark "Words" "words_nips" "$WORDS_NIPS_PATH" $REPEAT_TIMES 

# Jokes dataset
echo "Running Jokes dataset..."
JOKES_PATH="$HOME/datasets/Jokes/jester-data-1.xls_bin"
run_benchmark "Jokes" "jokes" "$JOKES_PATH" $REPEAT_TIMES 

# Twitter dataset
echo "Running Twitter dataset..."
TWITTER_PATH="$HOME/datasets/Twitter/twitter_bin"
run_benchmark "Twitter" "twitter" "$TWITTER_PATH" $REPEAT_TIMES 

# IMDB dataset
echo "Running IMDB dataset..."
IMDB_PATH="$HOME/datasets/IMDB/imdb_bin"
run_benchmark "IMDB" "imdb" "$IMDB_PATH" $REPEAT_TIMES 

echo "All benchmarks completed."
