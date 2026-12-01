# GJP \[SIGMOD '27 / PACMMOD '26\]

This repository contains the source code for [GJP \[SIGMOD '27 / PACMMOD '26\]](https://doi.org/10.1145/3856347), a GPU-accelerated, fast, and efficient density-aware matrix multiplication-based join-project algorithm.
Please cite the following paper if you utilize GJP in your research.

```bibtex
@article{lee2026gjp,
  author  = {Sungchul Lee and Suhyun Lee and Hanna Cha and Chaemin Lim and Youngsok Kim},
  title   = {{GJP: Fast and Efficient Join-Project Query Processing on GPUs Using Density-Aware Matrix Multiplication}},
  journal = {Proceedings of the ACM on Management of Data (PACMMOD)},
  volume  = {4},
  number  = {6},
  year    = {2026},
}
```

## System Configuration

The experiments in the paper were run on the following system:

- **OS:** Ubuntu 22.04.5 LTS (Linux 5.15.0)
- **CPU:** Intel Core i5-10600
- **Memory:** 128 GB DDR4-2666
- **GPU:** NVIDIA GeForce RTX 3090 (24 GB), driver 570.211.01
- **CUDA:** CUDA Toolkit 12.8

## Prerequisites

- CUDA Toolkit 12.8
- GCC 11 (C++17)
- CMake 3.24 or newer
- Python 3 with numpy, pandas, matplotlib and xlrd
- git, make, curl
- cuCollections and libcudf 26.02: downloaded during the build (see [Build](#build))

## Code Organization

| Path | Contents |
|---|---|
| `include/gjp/` | GJP (header-only): the implementation of mapping, the cost-driven strategy selector, and the DT-SparseBMM, DenseWIT and Tensor Core HGEMM engines |
| `baselines/` | Compared systems: PHJ-TR w/ deduplication ([Wu et al., SIGMOD '25](https://doi.org/10.1145/3709689)), TCUDB ([Hu et al., SIGMOD '22](https://doi.org/10.1145/3514221.3517869)) w/ mapping, [cuDF](https://github.com/rapidsai/cudf), and Tensor Core-based MM ([cuBLAS](https://docs.nvidia.com/cuda/cublas/) HGEMM) |
| `bench/` | Benchmark drivers, with the dataset loaders and the synthetic generator |
| `tools/` | Microbenchmarks that measure the cost-model parameters |
| `cmake/`, `third_party/` | Third-party code: the cuCollections download (CMake), nlohmann/json, and the libcudf install script |
| `experiments/` | Experiment scripts, result parsers and plotting scripts |
| `datasets/` | Dataset directory, with `prepare_datasets.py` |

## Build

`third_party/prepare_libcudf.sh` installs libcudf 26.02 (for the cuDF baselines) and a CMake (3.30.4 or newer) into `third_party/libcudf`, and that CMake builds everything. CMake downloads cuCollections during configuration.

```bash
./third_party/prepare_libcudf.sh                  # installs libcudf and CMake into third_party/libcudf
third_party/libcudf/bin/cmake --preset cudf       # configures a Release build in build/
third_party/libcudf/bin/cmake --build build -j    # builds the binaries into build/bin/
```

The build targets the GPU of the machine it runs on. To build for another GPU, give its compute capability at configuration, e.g. 86 for the RTX 3090:

```bash
third_party/libcudf/bin/cmake --preset cudf -DCMAKE_CUDA_ARCHITECTURES=86
```

To build without the cuDF baselines:

```bash
cmake --preset default                            # configures a Release build in build/
cmake --build build -j                            # builds the binaries into build/bin/
```

## Prepare Datasets

`datasets/prepare_datasets.py` downloads and prepares every dataset into `datasets/`:

```bash
python3 datasets/prepare_datasets.py
```

- **Real-world datasets.** The script downloads the 12 datasets and converts them into the column format the loaders read.
  - From [SNAP](https://snap.stanford.edu/data/index.html): Amazon, Enron, Slashdot, Twitter and roadNet.
  - From [GroupLens](https://grouplens.org/datasets/): MovieLens 1M and HetRec (delicious-2k).
  - From their own sites: [DBLP](https://dblp.org), [IMDB](https://developer.imdb.com/non-commercial-datasets/), [Jokes](https://goldberg.berkeley.edu/jester-data/) (Jester), [Words](https://archive.ics.uci.edu/dataset/164/bag+of+words) (UCI Bag of Words, NIPS) and [Protein](https://string-db.org) (STRING, human).
- **TPC-H and TPC-DS.** The script builds [tpch-dbgen](https://github.com/electrum/tpch-dbgen) and [tpcds-kit](https://github.com/gregrahn/tpcds-kit) and generates the required tables at SF 10.

To prepare only some of the datasets, pass them as options: `real` (all real-world datasets), `tpch`, `tpcds`, or dataset names (`movielens`, `hetrec`, `slashdot`, `amazon`, `roadnet`, `dblp`, `enron`, `protein`, `words`, `jokes`, `twitter`, `imdb`).

```bash
python3 datasets/prepare_datasets.py real tpch
python3 datasets/prepare_datasets.py dblp imdb
```

## Reproduce Figures

After building and preparing the datasets, one script runs every experiment of the figures and draws all graphs as PNG files into `experiments/graphs/`:

```bash
./experiments/reproduce_all.sh
```

The experiments of each figure can also be run separately. Each script writes its results under `experiments/results/`, and `python3 experiments/plotting/draw_all.py` draws all figures from them.

## Running

Every binary takes `--key=value` options.  A single-join benchmark reads a real workload with `--dataset`/`--path`, or generates a synthetic one:

```bash
build/bin/gjp_join_project --method=gjp --dataset=hetrec --path=datasets/HetRec/hetrec2011-delicious-2k_bin --t=10
build/bin/gjp_join_project --method=gjp --R_size=1000000 --S_size=1000000 --X_cardinality=10000 --Y_cardinality=10000 --Z_cardinality=10000 --zipf_y=1.0 --t=5
```
