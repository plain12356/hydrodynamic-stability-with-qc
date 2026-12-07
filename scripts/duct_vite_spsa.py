"""Second pass on the 2D variational solvers (the first pass in duct_quantum.py diverged for r = 5 VITE and
for SPSA):
  * residual-triggered VITE with step control (trust region + backtracking), Tikhonov-regularised
    McLachlan solve, growth when the unexplained residual fraction stays high while energy stalls, and
    a bracketed secant (regula falsi) Re continuation that only uses converged lambda_min values
  * noisy-gradient VQE: parameter-shift gradients of <D> and <P> estimated with finite shots, Adam,
    on the 5-qubit (16 modes per component) duct problem
Writes results_duct_vite_spsa.json.
"""
import json, time
import numpy as np
import scipy.linalg as la

src = open("duct_quantum.py").read()
pre = src.split("# ---------------------------------------------------------------- 1. truncation")[0]
mid = src[src.index("def apply_pauli_rot"):src.index("def vite_lambda_min")]
ns = {}
exec(pre, ns)
exec(mid, ns)
T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
rng = np.random.default_rng(99)
from duct2d import Duct
d = Duct(6, 6, 1.0)
lu, nu, Su, Psi, C = ns["spectral_basis"](d)
growth_circuit, n_params, circuit = ns["growth_circuit"], ns["n_params"], ns["circuit"]


def vite(H, m, theta, n_layers, dtau=0.15, rho_th=0.3, max_steps=6000, tol_var=1e-10, growth=None, max_layers=12):
    steps, evals, E_ref, check = 0, 0, None, 25
    while steps < max_steps:
        P_ = len(theta)
        states = growth_circuit(np.vstack([theta, theta + np.pi * np.eye(P_)]), m, n_layers)
        evals += P_ + 1
        psi, J = states[0], 0.5 * states[1:].T
        Hpsi = H @ psi
        E = psi @ Hpsi
        var = Hpsi @ Hpsi - E ** 2
        if var < tol_var:
            break
        M = J.T @ J
        V = J.T @ (Hpsi - E * psi)
        reg = 1e-8 * np.trace(M) / P_ + 1e-12
        sol = la.solve(M + reg * np.eye(P_), V, assume_a="pos")
        rho = max(var - V @ sol, 0) / var
        if steps % check == 0:
            if E_ref is not None and rho > rho_th and (E_ref - E) < 1e-3 * abs(E) + 1e-7 and n_layers < max_layers:
                n_layers += 1
                theta = np.concatenate([theta, np.zeros(n_params(m, n_layers) - P_)])
                if growth is not None:
                    growth.append({"step": steps, "layers": n_layers, "params": len(theta), "rho": rho, "E": E})
                E_ref = None
                continue
            E_ref = E
        step = -dtau * sol
        mx = np.abs(step).max()
        if mx > 0.2:
            step *= 0.2 / mx
        for _ in range(6):                          # backtracking: accept only non-increasing energy
            cand = growth_circuit((theta + step)[None, :], m, n_layers)[0]
            evals += 1
            if cand @ H @ cand <= E + 1e-13:
                break
            step *= 0.5
        theta = theta + step
        steps += 1
    return E, var, theta, n_layers, steps, evals


R = {"vite": {}, "noisy_vqe": {}}
for r in [4, 5]:
    K, m = 2 ** r, r + 1
    Dk, Pk = ns["truncated"](lu, nu, C, K)
    Re_t = ns["ReK"](Dk, Pk)
    theta, n_layers = rng.uniform(-0.5, 0.5, m), 1
    theta = np.concatenate([theta, rng.normal(0, 0.05, n_params(m, 1) - m)])
    growth, hist, tot_steps, tot_evals = [], [], 0, 0
    lo, hi = None, None                              # bracket: lambda(lo) > 0 > lambda(hi)
    Re_c = 0.9 * Re_t
    for it in range(14):
        H = np.diag(Dk) / Re_c + Pk
        E, var, theta, n_layers, st, ev = vite(H, m, theta, n_layers, growth=growth)
        tot_steps += st; tot_evals += ev
        hist.append({"Re": Re_c, "lambda_min": E, "var": var, "layers": n_layers, "params": len(theta),
                     "steps": st, "evals": ev})
        log(f"VITE r={r} it={it} Re={Re_c:.6f} lam={E:.3e} var={var:.1e} layers={n_layers} P={len(theta)} steps={st}")
        if abs(E) < 1e-9 and var < 1e-9:
            break
        if E > 0:
            lo = (Re_c, E)
        else:
            hi = (Re_c, E)
        if lo is None:
            Re_c *= 0.85
        elif hi is None:
            Re_c *= 1.15
        else:   # regula falsi in Re
            Re_c = lo[0] - lo[1] * (hi[0] - lo[0]) / (hi[1] - lo[1])
    R["vite"][f"r{r}"] = {"K": K, "qubits": m, "Re_target": Re_t, "Re_final": hist[-1]["Re"],
                          "rel_err": (hist[-1]["Re"] - Re_t) / Re_t, "history": hist, "growth": growth,
                          "total_steps": tot_steps, "total_state_evals": tot_evals,
                          "final_params": len(theta), "final_layers": n_layers}
    log(f"VITE r={r} final Re={hist[-1]['Re']:.8f} target {Re_t:.8f} rel {(hist[-1]['Re']-Re_t)/Re_t:.1e}")

# ---------------------------------------------------------------- noisy-gradient VQE (5 qubits)
r, K, m, L = 4, 16, 5, 4
Dk, Pk = ns["truncated"](lu, nu, C, K)
Re_t = ns["ReK"](Dk, Pk)
NN = d.Ny * d.Nz
Tu, Tvw = Su[:, :K], d.G @ Psi[:, :K]
g = np.sqrt(d.Uy ** 2 + d.Uz ** 2) + 1e-300
P_ = (L + 1) * m


def sampled_DP(c, shots):
    pD = c ** 2 / (c @ c)
    Dh = rng.choice(Dk, size=shots, p=pD).mean()
    u = Tu @ c[:K]; vw = Tvw @ c[K:]; v, w = vw[:NN], vw[NN:]
    s = (d.Uy * v + d.Uz * w) / g
    probs = np.concatenate([(u + s) ** 2 / 2, (-u + s) ** 2 / 2, (d.Uz * v - d.Uy * w) ** 2 / g ** 2])
    vals = np.concatenate([g / 2, -g / 2, np.zeros(NN)])
    Ph = rng.choice(vals, size=shots, p=probs / probs.sum()).mean()
    return Dh, Ph


def exact_DP(c):
    return c @ (Dk * c), c @ Pk @ c


for shots in [1000, 10000]:
    th = rng.uniform(-np.pi / 2, np.pi / 2, P_)
    mom, vel = np.zeros(P_), np.zeros(P_)
    lr, b1, b2 = 0.05, 0.9, 0.999
    traj, total = [], 0
    for k in range(400):
        batch = np.vstack([th, th + np.pi / 2 * np.eye(P_), th - np.pi / 2 * np.eye(P_)])
        cs = circuit(batch, m, L)
        DP = np.array([sampled_DP(c, shots) for c in cs])
        total += 2 * shots * len(cs)
        D0, P0 = DP[0]
        gD = (DP[1:P_ + 1, 0] - DP[P_ + 1:, 0]) / 2
        gP = (DP[1:P_ + 1, 1] - DP[P_ + 1:, 1]) / 2
        grad = -(gP * D0 - P0 * gD) / D0 ** 2           # gradient of f = -P/D
        mom = b1 * mom + (1 - b1) * grad
        vel = b2 * vel + (1 - b2) * grad ** 2
        th = th - lr * (mom / (1 - b1 ** (k + 1))) / (np.sqrt(vel / (1 - b2 ** (k + 1))) + 1e-12)
        if k % 20 == 19:
            De, Pe = exact_DP(cs[0])
            Re_true = De / abs(Pe) if Pe != 0 else np.inf
            traj.append({"iter": k + 1, "shots_total": total, "Re_true": Re_true, "rel_err": (Re_true - Re_t) / Re_t})
            log(f"noisy VQE shots={shots} iter={k+1} Re_true={Re_true:.4f} rel={(Re_true-Re_t)/Re_t:.2e} total={total:.2e}")
    c = circuit(th[None, :], m, L)[0]
    Dh, Ph = sampled_DP(c, 10 ** 6)
    R["noisy_vqe"][f"shots{shots}"] = {"Re_target": Re_t, "trajectory": traj, "final_rel_err": traj[-1]["rel_err"],
                                       "final_estimate_1e6": Dh / abs(Ph), "total_shots": total}

json.dump(R, open("results_duct_vite_spsa.json", "w"), indent=1, default=float)
log("done")
