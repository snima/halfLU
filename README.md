# halfLU

**Pivoting and scaling policies for half-precision LU factorization**

[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3872852-1F4E79)](https://doi.org/10.1145/3872852)
[![Code: Apache 2.0](https://img.shields.io/badge/code-Apache_2.0-1B5E4B)](LICENSE)
[![Data and docs: CC BY 4.0](https://img.shields.io/badge/data_%26_docs-CC_BY_4.0-1B5E4B)](https://creativecommons.org/licenses/by/4.0/)

Code, data and figures for the paper by Nima Sahraneshinsamani, José I. Aliaga, Sandra Catalán and José R. Herrero in *ACM Transactions on Mathematical Software* (2026).

[Paper](https://doi.org/10.1145/3872852) · [Project page](https://snima.github.io/halfLU) · [Supplement: growth-bound derivations](docs/supplement.pdf)

LU factorization in FP16 is fast on GPUs, but the largest FP16 number is 65,504 and rounding is coarse (u = 2⁻¹¹). halfLU treats two choices separately: which pivot to take, and when to rescale so that numbers stay in range.

> **Note on Figure 4 of the paper (December 2026).** Its "FP16+DS" panels show static equilibration, not dynamic scaling. [Details and a new experiment](#note-on-figure-4).

## Pivoting cost on an NVIDIA V100

At n = 61,440 the three proposed rules add 0.17% to 0.52% to the time of partial pivoting (PP).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overhead-dark.svg">
  <img src="docs/assets/overhead-light.svg" alt="Extra time over partial pivoting against matrix order, for the proposed and the classical rules">
</picture>

| n | PP time (ms) | PP TFLOPS | DP | GP | ScaP | ScPP | RP | CP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 7.97 | 0.011 | +1.34% | +1.07% | +1.91% | +2.70% | +6.25% | +2.04% |
| 2,048 | 35.99 | 0.156 | +1.00% | +0.60% | +1.37% | +1.99% | +4.57% | +2.00% |
| 10,240 | 183.25 | 3.91 | +1.85% | +0.47% | +0.87% | +0.23% | +3.03% | +4.08% |
| 61,440 | 4,052.20 | 38.16 | +0.52% | +0.21% | +0.17% | +0.97% | +0.70% | +6.33% |

Source: [`data/benchmark_results_custom_order.csv`](data/benchmark_results_custom_order.csv). Table 5 of the paper gives the same comparison with dynamic scaling enabled; its overheads are within 0.05 percentage points of these.

## The policies

| Rule | What it does | Search per step |
|---|---|---|
| **DP**, delayed pivoting | If the two largest entries of the column nearly tie (ratio below τ = 1.01), looks up to 6 columns ahead for a clearer pivot | up to 6 extra columns, only on a near tie |
| **GP**, geometric pivoting | Breaks a near tie by choosing the row best aligned with the pivot axis | two row norms, only on a near tie |
| **ScaP**, scattered pivoting | Takes the best pivot among the current, middle and last columns | 3 columns |
| PP, ScPP, RP, CP | Partial, scaled partial, rook and complete pivoting, for comparison | |

**Dynamic scaling (DS)** watches the diagonal of each factored panel. When it exceeds 0.25, the trailing columns are divided by a power of two. This is exact while values stay in the FP16 normal range; very small entries can still become subnormal or zero. An optional **predictive guard**, formulated for PP, bounds each update before it is applied.

## Quick start

No GPU is needed to redraw the figures from the CSV files:

```bash
git clone https://github.com/snima/halfLU.git
cd halfLU
pip install -r requirements.txt
make quick-reproduce                    # figures and table summaries, under a minute
python scripts/plot_project_page.py     # figures of this README and the project page
python scripts/plot_sparse_scaling.py   # figures of the note on Figure 4
```

With an NVIDIA GPU (Volta or newer) and CUDA 11.2 or newer:

```bash
make kernels CUDA_ARCH=sm_70            # validation kernels; sm_80 for A100, sm_90 for H100
make high-perf                          # Tensor Core benchmark
./high_perf_cuda/build/high_perf_lu_benchmark --n 2048 --method DP
```

See the [hardware requirements](docs/HARDWARE_REQUIREMENTS.md) and the [V100 runbook](docs/VOLTA_RUNBOOK.md).

## Where each result comes from

| In the paper | In this repository |
|---|---|
| Table 5, GPU overheads | [`benchmark_results_custom_order.csv`](data/benchmark_results_custom_order.csv), code in [`high_perf_cuda/`](high_perf_cuda) |
| Figure 5, sensitivity of DP | [`dp_sensitivity_full.csv`](data/dp_sensitivity_full.csv) (6,720 factorizations), [`sweep_dp_fp16.py`](scripts/sweep_dp_fp16.py) |
| Figures 1 to 3 | Published images in [`figures/paper/`](figures/paper); raw data not included yet |
| Figure 4 and Table 3 | Published images in [`figures/paper/heatmaps/`](figures/paper/heatmaps); see the [note](#note-on-figure-4). An independent rerun is in [`figure4_rerun.csv`](data/figure4_rerun.csv) |
| Table 4 | Raw data not included yet |
| Section 3, growth bounds | [`docs/supplement.pdf`](docs/supplement.pdf) |

## Note on Figure 4

While re-checking our experiments, we found a labelling error. In our scripts, an earlier static equilibration step carried the name "dynamic scaling" (`half_ds`), and its results were plotted as "FP16+DS". Figure 4 and the 55/63 coverage in Table 3 therefore show the effect of static equilibration ([Higham, Pranesh and Zounon, 2019](https://doi.org/10.1137/18M1229511)), not of Algorithm 4. The improvement from 26 to 55 finite results that the abstract attributes to scaling is therefore not due to dynamic scaling.

The published numbers are reproducible: an independent rerun of the same setup gives the same 26 and 55 of 63 finite results ([`figure4_rerun.csv`](data/figure4_rerun.csv)). On the matrices as given, dynamic scaling does not raise the count: Algorithm 4 gives 8 of 63 and Algorithm 5 gives 26.

This note is about the repository and is not an ACM correction notice.

### New experiment: dynamic scaling on scaled input

*Run in December 2026, after publication. It does not reproduce Figure 4.*

**With the pre-update guard (Algorithm 5), the number of finite solves hardly depends on how the input is scaled.** Without dynamic scaling it falls steeply once the largest entry comes close to the FP16 limit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sparse-sweep-dark.svg">
  <img src="docs/assets/sparse-sweep-light.svg" alt="Share of finite solves against input scale from 0.002 to 1, without dynamic scaling, with Algorithm 4 and with Algorithm 5, on the paper's nine matrices and on 170 further matrices">
</picture>

Each matrix is equilibrated and scaled so that its largest entry is θ × 65504, as proposed by Higham, Pranesh and Zounon, who suggest θ = 0.1.

| Runs with a finite refined error | FP16 | Algorithm 4 | Algorithm 5 |
|---|---:|---:|---:|
| Paper's 9 matrices, θ = 0.1 (of 63) | 62 | 63 | 63 |
| Paper's 9 matrices, θ = 0.5 (of 63) | 37 | 63 | 63 |
| 170 further matrices, θ = 0.1 (of 1190) | 1121 | 1083 | 1134 |
| 170 further matrices, θ = 0.5 (of 1190) | 764 | 996 | 1118 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sparse-heatmap-dark.svg">
  <img src="docs/assets/sparse-heatmap-light.svg" alt="Backward and forward error of nine matrices under seven pivoting rules at input scale 0.5. Without dynamic scaling 37 of 63 runs are finite; with the guard all 63 are">
</picture>

- **The guard does not beat a well-chosen static scale.** At θ = 0.1, FP16 alone already does almost as well. The heatmap shows θ = 0.5 because the effect is visible there.
- **Finite does not mean accurate.** At θ = 0.5 the guard raises the runs with a backward error of at most 1e-12 from 15 to 35 of 63. `pores_2` is finite but not solved, the Chebyshev problems keep large forward errors, and `west1505` with GP is less accurate with the guard.
- **Simulation.** The numbers come from an independent CPU reimplementation, not from the MATLAB code used for the paper. The paper states Algorithm 5 for partial pivoting; using it with the other rules is an extension.

Code, setup and data: [`experiments/sparse_scaling/`](experiments/sparse_scaling).

## Further experiments, not in the paper

**Preventing overflow in advance.** On graded matrices with a very wide range of magnitudes, checking for overflow after each panel finishes 3 of 36 runs, and the predictive guard finishes all 36. Finishing is not the same as being accurate: from n = 20,480 not every run keeps the sampled residual below 1, and from n = 40,960 none does.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/range-completion-dark.svg">
  <img src="docs/assets/range-completion-light.svg" alt="Runs finished out of three for each matrix order, with a check after each panel and with the predictive guard">
</picture>

**Accumulating in FP32.** At n = 61,440 it lowers the residual of the factors from 1.12 to 0.17 on random matrices and from 1.79 to 0.22 on graded ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/precision-dark.svg">
  <img src="docs/assets/precision-light.svg" alt="Residual of the factors against matrix order, with FP16 and FP32 accumulation">
</picture>

Data: [`nla_final_configurations.csv`](data/nla_final_configurations.csv) and [`nla_extension_configurations.csv`](data/nla_extension_configurations.csv). Scope and rules of these runs: [`ALGORITHM_CONTRACT.md`](docs/ALGORITHM_CONTRACT.md). The older documents in `docs/` use the table numbers of an earlier manuscript.

## Cite

```bibtex
@article{sahraneshinsamani2026halflu,
  author  = {Sahraneshinsamani, Nima and Aliaga, Jos{\'e} I. and
             Catal{\'a}n, Sandra and Herrero, Jos{\'e} R.},
  title   = {Pivoting and Scaling Policies for Half-Precision {LU} Factorization},
  journal = {ACM Transactions on Mathematical Software},
  year    = {2026},
  doi     = {10.1145/3872852}
}
```

## License and contact

Code is under [Apache 2.0](LICENSE); the Libertinus Serif font files in `scripts/fonts/` are under the [SIL Open Font License](scripts/fonts/OFL.txt); data, documentation and figures are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Questions: Nima Sahraneshinsamani, sahrans@uji.es.
