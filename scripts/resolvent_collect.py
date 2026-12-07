"""Collect the variational resolvent results from resolvent_variational.log (run stopped after the modal
certificate at dz = 0; the off-eigenvalue VITE runs were too slow and are replaced by exact values)."""
import json, re
import numpy as np, scipy.linalg as la
from resolvent import spectral_generator
from qstab import os_least_stable
R = {"alpha": 1.0, "Re": 2000.0, "K": 32, "qubits": 6, "sweep": [], "vqe_peak": [], "modal": {}}
for line in open("resolvent_variational.log"):
    m = re.search(r"w=([\d.]+) G_vite=([\d.]+) G_K=([\d.]+) G_full=([\d.]+) rel=([-\d.e+]+) steps=(\d+) layers=(\d+) P=(\d+)", line)
    if m:
        w, gv, gk, gf, rel, st, ly, P = m.groups()
        R["sweep"].append({"w": float(w), "G_vite": float(gv), "G_truncated": float(gk), "G_full_grid": float(gf),
                           "rel_err_vs_truncated": float(rel), "rel_err_vs_full": (float(gv)-float(gf))/float(gf),
                           "steps": int(st), "layers": int(ly), "params": int(P)})
    m = re.search(r"VQE peak L=(\d+) P=(\d+) G=([\d.]+) G_K=([\d.]+) rel=([-\d.e+]+)", line)
    if m:
        L, P, g, gk, rel = m.groups()
        R["vqe_peak"].append({"L": int(L), "params": int(P), "G": float(g), "rel_err": float(rel)})
    m = re.search(r"modal dz=([\d.e+-]+) lam_vite=([\d.e+-]+) lam_exact=([\d.e+-]+) steps=(\d+) layers=(\d+)", line)
    if m:
        dz, lv, le, st, ly = m.groups()
        R["modal"]["vite_at_eigenvalue"] = {"lambda_min_vite": float(lv), "lambda_min_exact": float(le),
                                           "steps": int(st), "layers": int(ly)}
Lt6 = spectral_generator(9, 1.0, 6000.0, 32)
c_ts = os_least_stable(9, 1.0, 6000.0, sigma=0.26 + 0j)
s_ts = -1j * c_ts
ev = la.eigvals(Lt6); s_K = ev[np.argmin(np.abs(ev - s_ts))]
R["modal"].update({"Re": 6000.0, "alpha": 1.0, "c_full_grid": [c_ts.real, c_ts.imag], "s_spectral": [s_K.real, s_K.imag],
                   "c_spectral": [(1j * s_K).real, (1j * s_K).imag]})
R["modal"]["exact_off_eigenvalue"] = []
for dz in [1e-3, 3e-3, 1e-2, 3e-2]:
    Z = (s_K + dz) * np.eye(32) - Lt6
    R["modal"]["exact_off_eigenvalue"].append({"dz": dz, "sigma_min": float(la.svdvals(Z)[-1])})
json.dump(R, open("results_resolvent_variational.json", "w"), indent=1, default=float)
print(len(R["sweep"]), len(R["vqe_peak"]), R["modal"])
