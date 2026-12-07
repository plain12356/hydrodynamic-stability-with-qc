"""Extend the VITE resolvent sweep (plane Poiseuille, Re=2000, alpha=1, K=32, 6 qubits) to the full range
w = 0.05 ... 1.0 of Fig. 2d. Same solver, settings and random seed as resolvent_variational.py: the sweep
starts at w=0.15 from the same random parameters, warm-starts upward to w=1.0, then downward from the
w=0.15 solution to w=0.05. Writes m5/results_resolvent_vite_full.json."""
import json, time
import numpy as np, scipy.linalg as la
from resolvent import spectral_generator, os_operators_dense, energy_generator, gain
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
rng = np.random.default_rng(5)
src = open("duct_vite_spsa.py").read(); pre = src.split("R = {\"vite\"")[0]; ns = {}; exec(pre, ns)
vite, n_params = ns["vite"], ns["n_params"]
real_embed = lambda H: np.block([[H.real, -H.imag], [H.imag, H.real]])
def H_of(Lt, w):
    Z = -1j * w * np.eye(len(Lt)) - Lt; return Z.conj().T @ Z
alpha, Re, nref, K = 1.0, 2000.0, 9, 32
Lt = spectral_generator(nref, alpha, Re, K)
A, B, h = os_operators_dense(nref, alpha, Re); Lfull = energy_generator(A, B)
m = int(np.log2(2 * K))
theta = rng.uniform(-0.3, 0.3, m); theta = np.concatenate([theta, rng.normal(0, 0.05, n_params(m, 1) - m)])
n_layers, growth = 1, []
up = [round(0.15 + 0.025 * k, 3) for k in range(0, 35)]          # 0.15 ... 1.0
down = [0.125, 0.1, 0.075, 0.05]
rows = []; saved = None
def solve(w, theta, n_layers):
    Hc = H_of(Lt, w); ev = la.eigvalsh(Hc); scale = ev[-1]
    gap = (ev[1] - ev[0]) / ev[-1]
    E, var, theta, n_layers, st, evs = vite(real_embed(Hc) / scale, m, theta, n_layers, dtau=0.5, max_steps=40000,
                                           tol_var=1e-14, growth=growth, max_layers=16)
    G_v = 1 / np.sqrt(max(E, 1e-300) * scale); G_K = 1 / np.sqrt(ev[0]); G_ref = gain(Lfull, w)[0]
    r = {"w": w, "G_vite": G_v, "G_truncated": G_K, "G_full_grid": G_ref, "rel_err_vs_truncated": (G_v - G_K) / G_K,
         "rel_err_vs_full": (G_v - G_ref) / G_ref, "rel_gap": gap, "steps": st, "state_evals": evs,
         "layers": n_layers, "params": len(theta), "var": var}
    log(f"w={w:.3f} gap={gap:.1e} G_vite={G_v:.4f} G_K={G_K:.4f} rel={r['rel_err_vs_truncated']:.1e} "
        f"vsfull={r['rel_err_vs_full']:.1e} steps={st} layers={n_layers} var={var:.1e}")
    return r, theta, n_layers
for w in up:
    r, theta, n_layers = solve(w, theta, n_layers); rows.append(r)
    if w == 0.15: saved = (theta.copy(), n_layers)
    json.dump({"rows": rows}, open("m5/results_resolvent_vite_full.json", "w"), indent=1, default=float)
theta, n_layers = saved
for w in down:
    r, theta, n_layers = solve(w, theta, n_layers); rows.append(r)
    json.dump({"rows": rows}, open("m5/results_resolvent_vite_full.json", "w"), indent=1, default=float)
rows.sort(key=lambda r: r["w"])
json.dump({"alpha": alpha, "Re": Re, "K": K, "qubits": m, "rows": rows}, open("m5/results_resolvent_vite_full.json", "w"),
          indent=1, default=float)
log("done")
