# Results: VCSR-MC vs rocSPARSE SpMM on AMD MI300A

These are the measurements behind the chart in `../figures/`. They cover the 300 SuiteSparse
matrices in `../bench300/corpus300.csv` on one AMD Instinct MI300A (gfx942, ROCm 7.2.4). They were
run on the `odyssey` node of the UOregon Frank cluster with the kernels in `../src/`, using the two
commands in the top-level README:

```bash
./reproduce_amd.sh --O 128 --tileK 128
./reproduce_amd.sh --O 256 --tileK 256
```

## Files

`results300_<tag>_S<S>T<T_k>_O<O>.csv` holds one configuration:

- `S`: segment width (columns of A per VCSR segment), or `auto` for `--segw auto`, which picks S per
  matrix (the chosen S is in the `segw` column);
- `T_k`: column tile of B and C per workgroup, capped at O;
- `O`: number of columns of the dense matrices B and C.

| O | T_k | S | File |
|---|---|---|---|
| 128 | 128 | auto | `results300_MI300A_opt_SautoT128_O128.csv` |
| 256 | 256 | auto | `results300_MI300A_opt_SautoT256_O256.csv` |

Each file has one row per (matrix, kernel, repetition). The kernels are `vcsr_mc`, `vcsr_mc_fp32`,
and rocSPARSE FP16 and FP32 with the hipSPARSE default, row_split, nnz_split and merge_path.

- `ms_median` is the median of 10 timed launches after 3 warm-ups, in one fresh process.
- Each (matrix, kernel) ran in 3 processes (`rep` 0 to 2). Matrices whose repetitions differed by
  more than 2x were rerun in 5 processes (`rep` 0 to 4), and those rows replace the first ones.
- The scripts take the median over repetitions.
- VCSR-MC times include the clear of C. rocSPARSE times are the compute call alone.
- `convert_ms` and `upload_ms` are the host conversion and the copy to the GPU, timed separately.

Every row passed validation. `../figures/plot_speedup_opt.py` draws the chart from these files.
