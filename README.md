# VCSR-MC vs rocSPARSE on AMD MI300A

VCSR-MC SpMM (sparse A * dense B = dense C) on AMD MI300A GPU

## 1. Get the matrices

```bash
./get_matrices.sh
```

This downloads the matrices listed in `bench300/corpus300.csv` from SuiteSparse into `matrices300/mtx/`.

## 2. Reproduce

Run this on a GPU node:

```bash
./reproduce_amd.sh
```

It does everything in one command:

1. records the host, ROCm, compiler and rocSPARSE versions in `logs/`;
2. builds `build/spmm_vcsr` for the GPU it finds (set `ARCH=gfx942` to choose);
3. checks every kernel against a CPU reference on one matrix;
4. runs the benchmark (`run.sh`) on all 300 matrices: 3 warm-up launches, then the median of
   10 timed launches, in 3 fresh processes per matrix and kernel, with noisy matrices rerun;
5. stops with an error if any result failed validation, and prints the speedups over rocSPARSE
   row_split and nnz_split, overall and by matrix size.

The defaults are O = 128, 256 and 512, T_k = 128 and 256, and S = `auto`. Options choose other
values, for example the two configurations in `results/`:

```bash
./reproduce_amd.sh --O 128 --tileK 128
./reproduce_amd.sh --O 256 --tileK 256
```

`./reproduce_amd.sh --help` lists every option. Results go to
`results300_<tag>_S<S>T<T_k>_O<O>.csv` in this directory, one file per configuration.

## 3. Charts

The measured CSVs are in `results/`. To redraw the chart in `figures/` from them:

```bash
python3 figures/plot_speedup_opt.py results figures
```

## FP64 kernel

The FP64 kernel (`src/vcsr_mc_fp64.cu`) is work in progress. `--fp64` adds it, and FP64
rocSPARSE, to a normal run:

```bash
./reproduce_amd.sh --fp64 --O 128 --tileK 128
```

To time one matrix:

```bash
build/spmm_vcsr --mtx matrices300/mtx/enron.mtx --algo vcsr_mc_fp64,rocsparse_fp64 \
    --rocsparse-alg row_split,nnz_split --O 128 --segw auto --tileK 128
```

## Files

```
CMakeLists.txt               build
reproduce_amd.sh             build, check, benchmark and summarize in one command
get_matrices.sh              download the corpus
run.sh                       the benchmark (called by reproduce_amd.sh)
bench300/run300.py           one process per (matrix, kernel) over the corpus
rerun_noisy.py               reruns matrices whose repetitions disagree
orig_table.py, analyze.py    speedup tables
figures/plot_speedup_opt.py  the speedup chart in figures/ (S = auto runs)
figures/plot_speedup_bars.py speedup charts for fixed-S runs (best S per O)
results/                     measured CSVs, one per configuration (results/README.md)
bench300/corpus300.csv       the 300 SuiteSparse matrices
src/vcsr_mc.cu               the VCSR-MC kernels (FP16, FP32) and format construction
src/vcsr_mc_fp64.cu          the FP64 VCSR-MC kernel (work in progress)
src/fp64_main.cpp            standalone FP64 driver (cmake --build build --target spmm_vcsr_fp64)
src/kernels.cu               the rocSPARSE baselines: hipSPARSE default and native
                             row_split, nnz_split, merge_path (FP32, FP16 inputs, FP64)
src/main.cpp                 driver: runs, times and validates the kernels
include/                     Matrix Market reader, CSR, binary CSR cache, RCM reordering,
                             format structs, FP64 kernel interface
reference/vcsr_tc.cu         VCSR-TC (Tensor Core CUDA)
ARCHITECTURE.md              format, kernels and measured results
```
