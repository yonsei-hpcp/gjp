#!/bin/bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

RESULT_DIR="${JOIN_AGGREGATE_SUM_AVG_RESULT_DIR:-$HOME/experiments/results/real_dataset/other_operators/join_aggregate_sum_avg}"
REPEAT_TIMES="${REPEAT_TIMES:-5}"
TCUDB_DENSITY_THRESHOLD="${TCUDB_DENSITY_THRESHOLD:-4096}"

MOVIELENS_1M_PATH="${MOVIELENS_1M_PATH:-$HOME/datasets/MovieLens_1M/ml-1m_bin}"
AMAZON_PATH="${AMAZON_PATH:-$HOME/datasets/Amazon/amazon0302_bin}"
DBLP_PATH="${DBLP_PATH:-$HOME/datasets/DBLP/dblp_processed_2020_bin}"
ENRON_PATH="${ENRON_PATH:-$HOME/datasets/Enron/email-Enron_bin}"
HETREC_PATH="${HETREC_PATH:-$HOME/datasets/HetRec/hetrec2011-delicious-2k_bin}"
IMDB_PATH="${IMDB_PATH:-$HOME/datasets/IMDB/imdb_bin}"
JOKES_PATH="${JOKES_PATH:-$HOME/datasets/Jokes/jester-data-1.xls_bin}"
PROTEIN_PATH="${PROTEIN_PATH:-$HOME/datasets/Protein/Protein_bin}"
SLASHDOT_PATH="${SLASHDOT_PATH:-$HOME/datasets/Slashdot/Slashdot0902_bin}"
TWITTER_PATH="${TWITTER_PATH:-$HOME/datasets/Twitter/twitter_bin}"
WORDS_PATH="${WORDS_PATH:-$HOME/datasets/Words/docword_nips_bin}"
ROADNET_PATH="${ROADNET_PATH:-$HOME/datasets/roadNet/roadnet_pa_processed_bin}"
TPCH_PATH="${TPCH_PATH:-$HOME/datasets/tpch_sf10}"

METHODS=(
    "gjp"
    "cudf"
    "phj_tr_hgb"
    "tcudb"
)

run_benchmark() {
    local benchmark="$1"
    local dataset_path="$2"
    local output_dir="$RESULT_DIR/$benchmark"
    mkdir -p "$output_dir"

    for method in "${METHODS[@]}"; do
        method_command join_aggregate "$method" || exit 1
        local output_file="$output_dir/$method.out"
        if [ -f "$output_file" ]; then
            echo "Removing existing output file: $output_file"
            rm -f "$output_file"
        fi

        echo "Running $method on $benchmark -> $output_file"

        local arguments=(
            --t="$REPEAT_TIMES"
            --dataset="$benchmark"
            --path="$dataset_path"
        )
        if [ "$method" = "tcudb" ]; then
            arguments+=(--threshold="$TCUDB_DENSITY_THRESHOLD")
        fi
        "${COMMAND[@]}" "${arguments[@]}" >> "$output_file" 2>&1
    done
}

mkdir -p "$RESULT_DIR"

# ==============================================================================
# Fig. 17(a): join-aggregate on 12 real-world datasets
# Uniform real-world value Join-Aggregate workload:
#   weight(y) = round(2048 / sqrt(raw_degree_S(y)))
#   SELECT R.x, S.z, SUM(R.weight * S.weight) FROM R, S
#   WHERE R.y == S.y
#   GROUP BY (x,z)
#   with x==z removed when the endpoint domains are the same.
# ==============================================================================
run_benchmark "movielens2_resource_allocation_sum" "$MOVIELENS_1M_PATH"
run_benchmark "hetrec_user_bookmark_resource_allocation_sum" "$HETREC_PATH"
run_benchmark "slashdot_resource_allocation_sum" "$SLASHDOT_PATH"
run_benchmark "amazon_edges_resource_allocation_sum" "$AMAZON_PATH"
run_benchmark "roadNet_resource_allocation_sum" "$ROADNET_PATH"
run_benchmark "dblp_resource_allocation_sum" "$DBLP_PATH"
run_benchmark "enron_resource_allocation_sum" "$ENRON_PATH"
run_benchmark "protein_resource_allocation_sum" "$PROTEIN_PATH"
run_benchmark "words_nips_resource_allocation_sum" "$WORDS_PATH"
run_benchmark "jokes_resource_allocation_sum" "$JOKES_PATH"
run_benchmark "twitter_resource_allocation_sum" "$TWITTER_PATH"
run_benchmark "imdb_resource_allocation_sum" "$IMDB_PATH"

# =================================================================================
# Fig. 17(b): TPC-H SF10 join-aggregate on five PK-FK edges
#   R(x,y,u) and S(y,z,v),
#   SUM(R.u * S.v), WHERE R.y == S.y, GROUP BY (x,z)
# discounted_revenue = L_EXTENDEDPRICE * (1 - L_DISCOUNT)
# Customer (C_MKTSEGMENT, C_CUSTKEY, 1) JOIN Orders (O_CUSTKEY, YEAR(O_ORDERDATE), O_TOTALPRICE) on C_CUSTKEY = O_CUSTKEY
# Orders (O_CUSTKEY, O_ORDERKEY, 1) JOIN Lineitem (L_ORDERKEY, L_SUPPKEY, discounted_revenue) on O_ORDERKEY = L_ORDERKEY
# Part (P_PROMO_FLAG, P_PARTKEY, 1) JOIN Lineitem (L_PARTKEY, 0, discounted_revenue) on P_PARTKEY = L_PARTKEY with 1995-09-01 <= L_SHIPDATE < 1995-10-01
# Supplier (S_NATIONKEY, S_SUPPKEY, 1) JOIN Lineitem (L_SUPPKEY, YEAR(L_SHIPDATE), discounted_revenue) on S_SUPPKEY = L_SUPPKEY with YEAR(L_SHIPDATE) in {1995, 1996}
# Partsupp (PS_SUPPKEY, (PS_PARTKEY, PS_SUPPKEY), PS_SUPPLYCOST) JOIN Lineitem ((L_PARTKEY, L_SUPPKEY), YEAR(L_SHIPDATE), L_QUANTITY) on the composite key, encoded as one integer ID
# =================================================================================

run_benchmark "tpch_q3_q18_segment_year_order_value_sum" "$TPCH_PATH"      #  Customer-Orders
run_benchmark "tpch_q7_q8_customer_supplier_revenue_sum" "$TPCH_PATH"      #  Orders-Lineitem
run_benchmark "tpch_q14_promo_revenue_sum" "$TPCH_PATH"                    #  Part-Lineitem
run_benchmark "tpch_q7_supplier_nation_year_revenue_sum" "$TPCH_PATH"      #  Supplier-Lineitem
run_benchmark "tpch_q9_supplier_year_supplycost_sum" "$TPCH_PATH"          #  PartSupp-Lineitem

echo "Join-aggregate workloads completed."