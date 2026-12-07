"""Variational resolvent gain for plane Poiseuille flow (Re = 2000, alpha = 1, beta = 0).

Spectral register: K = 32 energy-orthonormal clamped modes (complex amplitudes) -> real embedding of the
Hermitian H(z) = (z - L~)^H (z - L~) on 2K = 64 real amplitudes = 6 qubits.  G(w) = 1/sqrt(lambda_min).
Solvers: residual-triggered VITE (stand-in for PFRT-VITE) with warm starts along the frequency sweep, and
fixed-depth VQE (L-BFGS) at the peak frequency for comparison. Also a modal certificate: lambda_min(H(z))
vanishes at the Tollmien-Schlichting eigenvalue at Re = 6000.
Writes results_resolvent_variational.json.
"""
import json, time
import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize
from resolvent import spectral_generator, os_operators_dense, energy_generator, gain
from qstab import os_least_stable

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
rng = np.random.default_rng(5)
src = open("duct_vite_spsa.py").read()
pre = src.split("R = {\"vite\"")[0]
ns = {}
exec(pre, ns)                                 # vite(), growth_circuit, n_params, circuit, RatioObjective ...
vite, growth_circuit, n_params, circuit = ns["vite"], ns["growth_circuit"], ns["n_params"], ns["circuit"]


def real_embed(H):
    return np.block([[H.real, -H.imag], [H.imag, H.real]])


def H_of(Lt, w):
    Z = -1j * w * np.eye(len(Lt)) - Lt
    return Z.conj().T @ Z


alpha, Re, nref, K = 1.0, 2000.0, 9, 32
Lt = spectral_generator(nref, alpha, Re, K)
A, B, h = os_operators_dense(nref, alpha, Re)
Lfull = energy_generator(A, B)
m = int(np.log2(2 * K))
R = {"alpha": alpha, "Re": Re, "K": K, "qubits": m, "sweep": [], "vqe_peak": [], "modal": {}}

theta, n_layers, growth = rng.uniform(-0.3, 0.3, m), 1, []
theta = np.concatenate([theta, rng.normal(0, 0.05, n_params(m, 1) - m)])
total_steps = total_evals = 0
for w in [0.15, 0.2, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4]:
    Hc = H_of(Lt, w)
    ev = la.eigvalsh(Hc)
    scale = ev[-1]
    Hr = real_embed(Hc) / scale
    E, var, theta, n_layers, st, evs = vite(Hr, m, theta, n_layers, dtau=0.5, max_steps=40000, tol_var=1e-14,
                                           growth=growth, max_layers=16)
    total_steps += st; total_evals += evs
    G_v = 1 / np.sqrt(max(E, 1e-300) * scale)
    G_K = 1 / np.sqrt(ev[0])
    G_ref = gain(Lfull, w)[0]
    R["sweep"].append({"w": w, "G_vite": G_v, "G_truncated": G_K, "G_full_grid": G_ref,
                       "rel_err_vs_truncated": (G_v - G_K) / G_K, "rel_err_vs_full": (G_v - G_ref) / G_ref,
                       "steps": st, "state_evals": evs, "layers": n_layers, "params": len(theta), "var": var})
    log(f"w={w:.3f} G_vite={G_v:.3f} G_K={G_K:.3f} G_full={G_ref:.3f} rel={((G_v-G_K)/G_K):.1e} "
        f"steps={st} layers={n_layers} P={len(theta)} var={var:.1e}")
R["growth"] = growth
R["total_steps"], R["total_state_evals"] = total_steps, total_evals

# fixed-depth VQE at the peak (minimise <H>), hardware-efficient RY + CNOT ladder
w = 0.325
Hc = H_of(Lt, w); ev = la.eigvalsh(Hc); scale = ev[-1]
Hr = real_embed(Hc) / scale
G_K = 1 / np.sqrt(ev[0])
evals = 0
for L in [2, 4, 6, 8, 10, 12]:
    P_ = (L + 1) * m

    def fg(th):
        batch = np.vstack([th, th + np.pi / 2 * np.eye(P_), th - np.pi / 2 * np.eye(P_)])
        ps = circuit(batch, m, L)
        e = np.einsum("bi,bi->b", ps, (Hr @ ps.T).T)
        return e[0], (e[1:P_ + 1] - e[P_ + 1:]) / 2

    best = None
    for _ in range(4):
        res = minimize(fg, rng.uniform(-np.pi, np.pi, P_) * 0.5, jac=True, method="L-BFGS-B",
                       options={"maxiter": 6000, "ftol": 1e-16, "gtol": 1e-13})
        evals += res.nfev * (2 * P_ + 1)
        if best is None or res.fun < best.fun:
            best = res
    G_v = 1 / np.sqrt(max(best.fun, 1e-300) * scale)
    R["vqe_peak"].append({"L": L, "params": P_, "G": G_v, "G_truncated": G_K, "rel_err": (G_v - G_K) / G_K,
                          "state_evals_cumulative": evals})
    log(f"VQE peak L={L} P={P_} G={G_v:.3f} G_K={G_K:.3f} rel={(G_v-G_K)/G_K:.1e}")

# modal certificate at Re = 6000: lambda_min(H(z)) vanishes at the TS eigenvalue
Re6, a6 = 6000.0, 1.0
Lt6 = spectral_generator(nref, a6, Re6, K)
c_ts = os_least_stable(nref, a6, Re6, sigma=0.26 + 0j)                 # full-grid TS eigenvalue c
s_ts = -1j * a6 * c_ts                                                   # temporal eigenvalue of L
ev_L = la.eigvals(Lt6)
s_K = ev_L[np.argmin(np.abs(ev_L - s_ts))]
pts = []
for dz in [0.0, 1e-3, 3e-3, 1e-2]:
    z = s_K + dz
    Z = z * np.eye(K) - Lt6
    Hc = Z.conj().T @ Z
    evh = la.eigvalsh(Hc); scale = evh[-1]
    Hr = real_embed(Hc) / scale
    th0 = rng.uniform(-0.3, 0.3, m); th0 = np.concatenate([th0, rng.normal(0, 0.05, n_params(m, 1) - m)])
    E, var, th_, nl, st, evs = vite(Hr, m, th0, 1, dtau=0.5, max_steps=40000, tol_var=1e-16, max_layers=16)
    pts.append({"dz": dz, "lambda_min_vite": E * scale, "lambda_min_exact": evh[0], "sigma_min_vite": np.sqrt(max(E * scale, 0)),
                "steps": st, "layers": nl})
    log(f"modal dz={dz:.0e} lam_vite={E*scale:.2e} lam_exact={evh[0]:.2e} steps={st} layers={nl}")
R["modal"] = {"Re": Re6, "alpha": a6, "c_full_grid": [c_ts.real, c_ts.imag], "s_spectral": [s_K.real, s_K.imag],
              "points": pts}
json.dump(R, open("results_resolvent_variational.json", "w"), indent=1, default=float)
log("done")
