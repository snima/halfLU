# Input scaling and dynamic scaling on sparse matrices

New experiment, December 2026. It is not Figure 4 of the paper. The code here is an independent reimplementation that simulates binary16 arithmetic on a CPU; it is not the MATLAB code used for the paper.

## Files

| File | Content |
|---|---|
| `run.py` | Runs the experiment and downloads the matrices |
| `lu16.c` | Blocked FP16 LU with the seven pivoting rules, Algorithm 4 and Algorithm 5 |
| `solve16.c` | FP16 triangular solves |
| `matrices.txt` | The paper's 9 matrices and 170 further ones, with their SuiteSparse groups |
| [`data/sparse_scaling.csv`](../../data/sparse_scaling.csv) | All runs behind the two figures and the table: 179 matrices, 7 rules, 9 inputs, DS off, Algorithm 4 and Algorithm 5 |
| [`data/figure4_rerun.csv`](../../data/figure4_rerun.csv) | Rerun of the setup behind Figure 4 of the paper |

An empty or `nan` error means that the run gave no finite result.

## Run

```bash
python run.py out.csv pores_2 west1505          # selected matrices, all inputs
python run.py out.csv --set paper               # the paper's nine matrices
python run.py out.csv --set further             # the 170 further matrices (slow)
python run.py out.csv --set paper --figure4     # the setup behind Figure 4
python ../../scripts/plot_sparse_scaling.py     # figures from the stored CSV
```

Needs Python with numpy and scipy, and GCC 12 or newer (for `_Float16`).

## Setup

- **Input.** `as given`, or rows and then columns scaled to maximum 1 and the matrix multiplied by θ × 65504, for eight values of θ from 0.002 to 1.
- **Factorization.** Blocked right-looking LU, block size 64, pivot search inside the panel, every product and difference rounded to binary16. τ = 1.01, lookahead 6, t = 0.25.
- **Solve.** Exact solution x = 1. The first solve is in FP16, with inner products accumulated in FP32 and the right-hand side scaled by one power of two. At most 50 refinement steps with FP64 residuals follow, and the last iterate is reported.
- **Algorithm 5 with other rules.** The paper states it for partial pivoting. Here it is used with all seven rules. For GP and ScPP the multiplier bound behind the guard is not proved.
- **`--figure4`.** Input as given, or equilibrated to maximum 1 and multiplied by 100. No dynamic scaling, pivot search over the whole trailing matrix, right-hand side not scaled. This gives 26 and 55 finite results of 63, as printed in the paper.
- **Choice of matrices.** Real square SuiteSparse matrices of order 100 to 1,600, spread over groups and problem kinds. Matrices with a condition number of 1e15 or more were left out. 92 of the 170 had been used in earlier trials of ours; the other 78 had not.

Errors near the FP64 roundoff level can vary with the numerical libraries. A second run on `b2_ss`, `pores_2` and `west1505` gave the same finite and non-finite results in all 567 cases.
