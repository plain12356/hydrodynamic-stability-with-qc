#!/bin/sh
# Reproduces every result file and every data figure of the paper.
# Run from the top folder of the repository:  sh run_all.sh
# The steps are listed in dependency order. Each step can also be run on its own once its inputs exist.
# All scripts run inside scripts/, and their result files (*.json) are written there.
# Run logs go to logs/ and figures to figures/ at the top of the repository.
set -e
cd "$(dirname "$0")"
mkdir -p logs figures scripts/m6
cd scripts
export PYTHONPATH="$(pwd):$(pwd)/m5"
export MPLBACKEND=Agg
run() { echo "== $*"; "$@"; }

# 1. Classical reference values and grid encodings (Table 1, Fig. 3a, Supplementary Fig. 1, Supplementary Table 1)
run python3 run_m1.py                      > ../logs/run_m1.log
run python3 summary.py                     > ../logs/summary.log
run python3 measure2.py                    > ../logs/measure2.log
run python3 cond_sectors.py                > ../logs/cond_sectors.log
(cd m8 && run python3 gap_spectral.py      > ../../logs/gap_spectral.log)

# 2. Channel encodings and variational solvers (Supplementary Figs. 2 and 3)
run python3 vqe_m2.py                      > vqe_m2.log          # vqe_spec.py reads this log
run python3 vqe_spec.py                    > ../logs/vqe_spec.log

# 3. Square duct (Table 1, Fig. 3c,d, Fig. 4a, Supplementary Figs. 2, 3 and 5, Supplementary Table 2)
run python3 duct_bench.py                  > ../logs/duct_bench.log
run python3 duct_quantum.py                > ../logs/duct_quantum.log
run python3 duct_trunc_tensor.py           > ../logs/duct_trunc_tensor.log
run python3 duct_trunc_f1.py               > ../logs/duct_trunc_f1.log
run python3 duct_trunc_bound.py            > ../logs/duct_trunc_bound.log
run python3 duct_vite_spsa.py              > ../logs/duct_vite_spsa.log
run python3 m5/rerun_duct.py               > ../logs/rerun_duct.log
run python3 m5/duct_settings.py            > ../logs/duct_settings.log
run python3 m5/theory_curves.py            > ../logs/theory_curves.log

# 4. Resolvent and modal analysis (Fig. 4b,c, Supplementary Fig. 4, eigenvalue certificate)
run python3 resolvent.py                   > ../logs/resolvent.log
run python3 sector_gaps.py                 > ../logs/sector_gaps.log
run python3 sector_gaps_K.py               > ../logs/sector_gaps_K.log
run python3 resolvent_vite_parity.py       > ../logs/resolvent_vite_parity.log
run python3 resolvent_vite_full.py         > ../logs/resolvent_vite_full.log
run python3 resolvent_variational.py       > resolvent_variational.log   # resolvent_collect.py reads this log
run python3 resolvent_collect.py           > ../logs/resolvent_collect.log

# 5. Shot noise (Fig. 4d)
run python3 noisy_sweep.py 40              > ../logs/noisy_sweep_it40.log
run python3 noisy_sweep.py 10              > ../logs/noisy_sweep_it10.log

# 6. Measurement circuits: DST-I, compiled corrections and reflections (Fig. 5, Supplementary Tables 3 to 5)
run python3 m5/dst_circuit.py --draper     > ../logs/dst_circuit_draper.log
run python3 m5/resource_3d.py              > ../logs/resource_3d.log
run python3 m5/compile_k.py 3 3 5,6,7,8,9  > ../logs/compile_k3_r3.log
run python3 m5/compile_k.py 3 4 6,7,8      > ../logs/compile_k3_r4.log
run python3 m5/compile_k.py 4 4 6,7,8,9    > ../logs/compile_k4_r4.log
run python3 m5/compile_k.py 4 5 7,8        > ../logs/compile_k4_r5.log
run python3 m5/compile_k.py 5 5 7,8,9      > ../logs/compile_k5_r5.log
run python3 m5/compile_k.py 6 6 9          > ../logs/compile_k6_r6.log
run python3 m5/compile_k.py 7 7 9,10       > ../logs/compile_k7_r7.log
run python3 m5/compile_k.py 8 8 9          > ../logs/compile_k8_r8.log
run python3 m5/compile_kK.py 8 8 9 160     > ../logs/compile_k8_r8_K160.log
run python3 m5/compile_kK.py 8 8 9 192     > ../logs/compile_k8_r8_K192.log
(cd m7 && run python3 cxcount.py           > ../../logs/cxcount.log)
(cd m7 && run python3 pos2.py              > ../../logs/pos2.log)
(cd m7 && run python3 permode.py           > ../../logs/permode.log)

# 7. Hardware-noise simulations (Supplementary Fig. 6, Supplementary Tables 6 and 7)
run python3 m6_noise_setup.py              > ../logs/m6_noise_setup.log
run python3 m6_noise_sim.py                > ../logs/m6_noise_sim.log
run python3 m6_noise_floor.py              > ../logs/m6_noise_floor.log
run python3 m6_noise_hybrid.py             > ../logs/m6_noise_hybrid.log
run python3 m6_noise_extra.py              > ../logs/m6_noise_extra.log

# 8. Figures
run python3 figures.py                     > ../logs/figures.log
echo "All results and figures reproduced."
