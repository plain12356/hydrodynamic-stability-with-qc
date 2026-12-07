# Hydrodynamic stability as a ground-state problem on quantum computers: code

This repository contains the Python code that produces every numerical result and every data figure of the paper.
All quantum results are classical simulations of the circuits.

## Requirements

Python 3.11 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

The results in the paper were produced with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11, qiskit 2.6 and qiskit-aer 0.18.
Qiskit is needed only for the circuit constructions (`m5/dst_circuit.py`, `m7/`) and the hardware-noise simulations (`m6_*.py`).

## Running everything

The repository has three folders. `scripts/` holds all Python code, `data/` holds the result files of the paper and `figures/` receives the figures.

Download the repository as a zip file, unpack it and run, from the unpacked folder,

```
sh run_all.sh
```

The script runs every step in dependency order. It writes the result files (`*.json`) inside `scripts/`, the run logs to `logs/` and the figures, as PDF and PNG, to `figures/`.
To run a single script by hand, change to `scripts/` first and set `PYTHONPATH` as in `run_all.sh`. The scripts in `scripts/m7/` and `scripts/m8/` are run from inside their own folders.

The complete run takes about three and a half hours on one core. More than half of this time is spent in the numerical compilation of the correction circuits (`m5/compile_k.py` and `m5/compile_kK.py` for 64 to 256 modes).
Each step can also be run on its own once the result files it reads exist.

## Published result files

The folder `data/` holds the result files from which the figures in the paper were drawn. To redraw the published figures from them without running any computation, use

```
cd scripts
python3 figures.py --published
```

`data/m6/setup.json` and `data/m6/setup.npz` hold the compiled circuit used in the hardware-noise simulations of the paper. Copying them to `scripts/m6/` and then running `m6_noise_sim.py`, `m6_noise_floor.py`, `m6_noise_hybrid.py` and `m6_noise_extra.py` reproduces the published noise results exactly.

## Where each result comes from

All script and result paths in this table are relative to `scripts/`.

| Paper item | Script(s) | Result file(s) |
|---|---|---|
| Table 1 (classical benchmarks) | `run_m1.py`, `summary.py`, `duct_bench.py` | `results.json`, `summary.json`, `results_duct.json` |
| Fig. 3a (shots against grid size) | `run_m1.py`, `measure2.py`, `m5/theory_curves.py` | `results.json`, `results_measure.json`, `m5/results_theory.json` |
| Fig. 3b (relative bottom gap) | `cond_sectors.py`, `m8/gap_spectral.py` | `m5/results_cond_sectors.json`, `m8/results_gap_spectral.json` |
| Fig. 3c (truncation error and bound) | `m5/theory_curves.py`, `duct_trunc_tensor.py`, `duct_trunc_bound.py` | `m5/results_theory.json`, `results_duct_trunc_tensor.json`, `m5/results_duct_trunc_bound.json` |
| Fig. 3d (Newton update and regula falsi) | `m5/rerun_duct.py`, `duct_vite_spsa.py` | `m5/results_duct_vite_newton.json`, `results_duct_vite_spsa.json` |
| Fig. 4a (duct, VQE and VITE) | `duct_quantum.py`, `m5/rerun_duct.py` | `results_duct_quantum.json`, `m5/results_duct_vite_newton.json` |
| Fig. 4b,c (resolvent gain, sector VITE) | `resolvent.py`, `sector_gaps_K.py`, `resolvent_vite_parity.py`, `resolvent_vite_full.py` | `results_resolvent_classical.json`, `m5/results_sector_gaps_K.json`, `m5/results_resolvent_vite_parity.json`, `m5/results_resolvent_vite_full.json` |
| Fig. 4d (sweep under shot noise) | `noisy_sweep.py 40`, `noisy_sweep.py 10` | `results_noisy_sweep_it40.json`, `results_noisy_sweep_it10.json` |
| Fig. 5 (cost of the correction) | `m5/compile_k.py`, `m5/compile_kK.py`, `m7/pos2.py`, `m7/permode.py` | `m5/results_compile_k*_r*.json`, `m7/pos2.json`, `m7/permode.json` |
| Fig. 6 (scaling with dimension) | `figures.py` | computed directly |
| Eigenvalue certificate and in-sector gaps quoted in the text | `resolvent_variational.py`, `resolvent_collect.py`, `sector_gaps.py` | `results_resolvent_variational.json`, `m5/results_sector_gaps.json` |
| Supplementary Fig. 1 and Supplementary Table 1 (grid encodings) | `run_m1.py`, `measure2.py`, `cond_sectors.py` | `results.json`, `results_measure.json`, `m5/results_cond_sectors.json` |
| Supplementary Fig. 2 (encodings and duct registers) | `vqe_m2.py`, `vqe_spec.py`, `duct_trunc_tensor.py`, `duct_trunc_f1.py` | `results_vqe.json`, `results_duct_trunc_tensor.json`, `results_duct_trunc_diag.json` |
| Supplementary Fig. 3 and Supplementary Table 2 (duct shots and solvers) | `vqe_spec.py`, `duct_quantum.py`, `m5/duct_settings.py`, `m5/rerun_duct.py` | `results_vqe.json`, `results_duct_quantum.json`, `m5/results_duct_settings.json`, `m5/results_duct_vite_newton.json` |
| Supplementary Fig. 4 (resolvent truncation) | `resolvent.py`, `sector_gaps_K.py` | `results_resolvent_classical.json`, `m5/results_sector_gaps_K.json` |
| Supplementary Fig. 5 (optimization with shot noise) | `m5/rerun_duct.py` | `m5/results_duct_noisy_vqe_split.json` |
| Supplementary Table 3 (resource model) | `m5/dst_circuit.py --draper`, `m5/resource_3d.py` | `m5/results_dst_circuit_draper.json`, `m5/results_resource.json` |
| Supplementary Table 4 (reflection cost) | `m7/cxcount.py`, `m7/pos2.py`, `m7/permode.py` | `m7/cx_table.json`, `m7/pos2.json`, `m7/permode.json` |
| Supplementary Table 5 (compiled corrections) | `m5/compile_k.py`, `m5/compile_kK.py` | `m5/results_compile_k*_r*.json` |
| Supplementary Fig. 6 and Supplementary Tables 6 and 7 (hardware noise) | `m6_noise_setup.py`, `m6_noise_sim.py`, `m6_noise_floor.py`, `m6_noise_hybrid.py`, `m6_noise_extra.py` | `m6/setup.json`, `m6/setup.npz`, `m6/results_noise.json` |

All figures are drawn by `figures.py`. Figs. 1 and 2 of the main text are drawings and are not produced by this code.

## Shared modules

- `qstab.py`: finite-difference operators, base flows, energy-stability and Orr-Sommerfeld operators, spectral bases and classical reference solvers.
- `duct2d.py`: the square-duct problem.
- `resolvent.py`: Orr-Sommerfeld operators in the clamped-mode basis, the resolvent gain and the operator $H(\zeta)$.
- `m5/compile_correction.py`: the target unitary of the correction.
- `m5/dst_circuit.py`: the exact DST-I circuit.
- `m6_common.py`: circuits and noise models for the hardware-noise simulations.
- `m7/cauchy.py`, `m7/refl.py`, `m7/cost.py`, `m7/cost2.py`: clamped modes in the sine basis, matrix product state preparation and CNOT cost of the reflections.

Some scripts reuse the solvers defined in other scripts by reading and executing their source. For example, `duct_quantum.py` reuses the circuit simulator of `vqe_m2.py`, and the VITE scripts reuse `duct_vite_spsa.py`. The scripts should therefore be kept together in the folder layout of this repository.

## Reproducibility

All random starting points use fixed seeds. Floating-point results still differ slightly between machines and library builds, and numerical optimization can amplify these differences. A complete run on a different machine gave the following.

- The classical reference values in Table 1 agree with the paper to the digits shown, except the extrapolated Orr-Sommerfeld value, which can change by 0.01 (5772.19 instead of 5772.20). It uses the two finest grids, where the precision is limited by the $h^{-4}$ terms.
- The shot-count, gap, truncation, Newton-update, resolvent and reflection-cost results (Fig. 3, Fig. 4b,c, Fig. 6, Supplementary Figs. 1, 3 and 4, Supplementary Tables 1, 3 and 4) agree with the paper.
- The variational results that start from random parameters (Fig. 4a, Fig. 4d, Supplementary Figs. 2a and 5, Supplementary Table 2) follow different optimization paths and differ in detail but not in trend.
- The numerically compiled corrections can need a different number of staircases (Fig. 5, Supplementary Table 5). The hardware-noise results depend on the compiled circuit (Supplementary Fig. 6, Supplementary Tables 6 and 7). With the circuit in `data/m6/` they are reproduced exactly.
