# halfLU

**Pivoting and scaling policies for half-precision LU factorization**

[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3872852-1F4E79)](https://doi.org/10.1145/3872852)
[![Code: Apache 2.0](https://img.shields.io/badge/code-Apache_2.0-1B5E4B)](LICENSE)
[![Data and docs: CC BY 4.0](https://img.shields.io/badge/data_%26_docs-CC_BY_4.0-1B5E4B)](https://creativecommons.org/licenses/by/4.0/)

Code, data and figures for the paper by Nima Sahraneshinsamani, José I. Aliaga, Sandra Catalán and José R. Herrero in *ACM Transactions on Mathematical Software* (2026).

[Paper](https://doi.org/10.1145/3872852) · [Project page](https://snima.github.io/halfLU) · [Supplement: growth-bound derivations](docs/supplement.pdf)

LU factorization in FP16 is fast on GPUs, but the largest FP16 number is 65,504 and rounding is coarse (u = 2⁻¹¹). halfLU treats two choices separately: which pivot to take, and when to rescale so that numbers stay in range.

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
python scripts/plot_project_page.py     # the figures shown here and on the project page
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
| Figures 1 to 4 | Published images in [`figures/paper/`](figures/paper); raw data not included yet |
| Tables 3 and 4 | Raw data not included yet |
| Section 3, growth bounds | [`docs/supplement.pdf`](docs/supplement.pdf) |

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
