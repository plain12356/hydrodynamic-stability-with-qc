"""Resolvent gain of plane Poiseuille flow (Re=2000, alpha=1, K=32 clamped modes) with VITE over the full range
w = 0.05 ... 1.0, using the centreline-reflection symmetry. H(z) commutes with the parity P = diag((-1)^k) of the
clamped modes, so it splits into an even and an odd 16-mode sector; each sector is solved on 5 qubits (real
embedding of 16 complex amplitudes) and G = max(G_even, G_odd). Same VITE solver and settings as
resolvent_variational.py; each sector sweep starts at w=0.15 from random parameters, warm-starts up to 1.0,
then down from the w=0.15 solution to 0.05. Writes m5/results_resolvent_vite_parity.json."""
import json, time, numpy as np, scipy.linalg as la
from resolvent import spectral_generator, os_operators_dense, energy_generator, gain
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
src = open("duct_vite_spsa.py").read(); pre = src.split("R = {\"vite\"")[0]; ns = {}; exec(pre, ns)
vite, n_params = ns["vite"], ns["n_params"]
real_embed = lambda H: np.block([[H.real, -H.imag], [H.imag, H.real]])
alpha, Re, nref, K = 1.0, 2000.0, 9, 32
Lt = spectral_generator(nref, alpha, Re, K)
A, B, h = os_operators_dense(nref, alpha, Re); Lfull = energy_generator(A, B)
Pp = np.diag([(-1.0) ** k for k in range(K)])
comm = np.linalg.norm(Lt @ Pp - Pp @ Lt) / np.linalg.norm(Lt)
log("parity commutator", comm)
sectors = {"even": np.arange(0, K, 2), "odd": np.arange(1, K, 2)}
m = int(np.log2(2 * K // 2))                         # 5 qubits per sector
up = [round(0.15 + 0.025 * k, 3) for k in range(35)]; down = [0.125, 0.1, 0.075, 0.05]
res = {}
for name, idx in sectors.items():
    rng = np.random.default_rng(5)
    theta = np.concatenate([rng.uniform(-0.3, 0.3, m), rng.normal(0, 0.05, n_params(m, 1) - m)])
    n_layers, growth, rows, saved = 1, [], [], None
    def solve(w, theta, n_layers):
        Z = -1j * w * np.eye(K) - Lt; H = (Z.conj().T @ Z)[np.ix_(idx, idx)]
        ev = la.eigvalsh(H); sc = ev[-1]
        E, var, theta, n_layers, st, evs = vite(real_embed(H) / sc, m, theta, n_layers, dtau=0.5, max_steps=40000,
                                               tol_var=1e-14, growth=growth, max_layers=16)
        G_v, G_s = 1 / np.sqrt(max(E, 1e-300) * sc), 1 / np.sqrt(ev[0])
        r = {"w": w, "G_vite": G_v, "G_sector": G_s, "rel_err": (G_v - G_s) / G_s, "rel_gap": (ev[1] - ev[0]) / ev[-1],
             "steps": st, "state_evals": evs, "layers": n_layers, "params": len(theta), "var": var}
        log(f"{name:4s} w={w:.3f} gap={r['rel_gap']:.1e} G={G_v:.4f} G_sec={G_s:.4f} rel={r['rel_err']:.1e} steps={st} layers={n_layers}")
        return r, theta, n_layers
    for w in up:
        r, theta, n_layers = solve(w, theta, n_layers); rows.append(r)
        if w == 0.15: saved = (theta.copy(), n_layers)
    theta, n_layers = saved
    for w in down:
        r, theta, n_layers = solve(w, theta, n_layers); rows.append(r)
    res[name] = sorted(rows, key=lambda r: r["w"])
comb = []
for re_, ro in zip(res["even"], res["odd"]):
    w = re_["w"]; Z = -1j * w * np.eye(K) - Lt; G_K = 1 / np.sqrt(la.eigvalsh(Z.conj().T @ Z)[0]); G_ref = gain(Lfull, w)[0]
    G = max(re_["G_vite"], ro["G_vite"])
    comb.append({"w": w, "G_vite": G, "sector": "even" if re_["G_vite"] >= ro["G_vite"] else "odd", "G_truncated": G_K,
                 "G_full_grid": G_ref, "rel_err_vs_truncated": (G - G_K) / G_K, "rel_err_vs_full": (G - G_ref) / G_ref})
log("max |rel err vs 32-mode| =", max(abs(c["rel_err_vs_truncated"]) for c in comb))
json.dump({"alpha": alpha, "Re": Re, "K": K, "qubits_per_sector": m, "parity_commutator": comm, "sectors": res,
           "combined": comb}, open("m5/results_resolvent_vite_parity.json", "w"), indent=1, default=float)
log("done")
