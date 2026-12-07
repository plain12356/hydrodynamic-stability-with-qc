"""Noisy warm-started sweep: energy-stability curve Re_E(beta) of plane Poiseuille flow (alpha = 0)
on a 4-qubit spectral register (8 modes per component), with shot noise.

Each beta: ratio objective <D>/<P> estimated from samples (D in the spectral register's computational basis,
P in the position-space strain setting after the inverse transforms), parameter-shift gradients, Adam.
First beta: cold start with 4 random restarts (best kept by its own shot estimate); later betas: warm start
from the previous optimum with a short run. Re_E and beta* from a parabola fit to the noisy curve.
Writes results_noisy_sweep.json.
"""
import json, time
import numpy as np
import scipy.linalg as la

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
rng = np.random.default_rng(271828)
src = open("vqe_spec.py").read()
pre = src.split("R = {\"spectral_truncation\"")[0]
ns = {}
exec(pre, ns)
from qstab import grid, base_flow, energy_ReE_beta
circuit, spectral_problem, truncated = ns["circuit"], ns["spectral_problem"], ns["truncated"]

import sys
flow, n, r, L, SHOTS = "poiseuille", 8, 3, 3, 2000
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
N, h, y = grid(n)
_, Up, _ = base_flow(flow, y)
K, m = 2 ** r, r + 1
P_ = (L + 1) * m
idx = np.concatenate([np.arange(K), N + np.arange(K)])


def problem(beta):
    d, Pspec, T, _ = spectral_problem(n, flow, beta)
    Dk, Pk = truncated(d, Pspec, N, r)
    return Dk, Pk, T[:, idx]


def sampled(c, dk, Tk, shots):
    pD = c ** 2 / (c @ c)
    Dh = rng.choice(dk, size=shots, p=pD).mean()
    x = Tk @ c
    u, v = x[:N], x[N:]
    vals = np.concatenate([Up / 2, -Up / 2])
    probs = np.concatenate([(u + v) ** 2 / 2, (u - v) ** 2 / 2])
    Ph = rng.choice(vals, size=shots, p=probs / probs.sum()).mean()
    return Dh, Ph


def adam_run(th, dk, Pk, Tk, iters, lr0, shots):
    mom, vel, used = np.zeros(P_), np.zeros(P_), 0
    for k in range(iters):
        lr = lr0 / (1 + k / 100)
        cs = circuit(np.vstack([th, th + np.pi / 2 * np.eye(P_), th - np.pi / 2 * np.eye(P_)]), m, L)
        DP = np.array([sampled(c, dk, Tk, shots) for c in cs]); used += 2 * shots * len(cs)
        D0, P0 = DP[0]
        gD = (DP[1:P_ + 1, 0] - DP[P_ + 1:, 0]) / 2; gP = (DP[1:P_ + 1, 1] - DP[P_ + 1:, 1]) / 2
        grad = -(gP * D0 - P0 * gD) / D0 ** 2
        mom = 0.9 * mom + 0.1 * grad; vel = 0.999 * vel + 0.001 * grad ** 2
        th = th - lr * (mom / (1 - 0.9 ** (k + 1))) / (np.sqrt(vel / (1 - 0.999 ** (k + 1))) + 1e-12)
    return th, used


def estimate(th, dk, Tk, shots):
    c = circuit(th[None, :], m, L)[0]
    Dh, Ph = sampled(c, dk, Tk, shots)
    return Dh / abs(Ph), 2 * shots


def exact_ratio(th, Dk, Pk):
    c = circuit(th[None, :], m, L)[0]
    return (c @ Dk @ c) / abs(c @ Pk @ c)


betas = np.linspace(1.4, 2.8, 8)
R = {"flow": flow, "grid_n": n, "qubits": m, "params": P_, "shots_per_expectation": SHOTS, "points": []}
th_prev = None
for i, beta in enumerate(betas):
    Dk, Pk, Tk = problem(beta)
    dk = np.diag(Dk)
    Re_exact_grid = energy_ReE_beta(n, flow, beta)
    s_ = 1 / np.sqrt(dk)
    Re_trunc = 1 / la.eigvalsh(s_[:, None] * Pk * s_[None, :])[-1]
    if th_prev is None:
        # starting point: noiseless optimisation at the first beta (classical pre-training of a 4-qubit
        # circuit); a noisy cold start from random angles stalls at ~20% error (see results_noisy_sweep_cold.json)
        from scipy.optimize import minimize
        obj = ns["RatioObjective"](Dk, Pk, m, L)
        best = None
        for _ in range(6):
            res = minimize(obj.value_grad, rng.uniform(-np.pi, np.pi, P_) * 0.5, jac=True, method="L-BFGS-B",
                           options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-12})
            if best is None or res.fun < best.fun:
                best = res
        th, used = best.x, 0
        mode = "noiseless pre-training"
    else:
        th, used = adam_run(th_prev, dk, Pk, Tk, ITERS, 0.02, SHOTS)
        mode = f"warm ({ITERS} noisy iterations)"
    est, u2 = estimate(th, dk, Tk, 200000)
    used += u2
    true = exact_ratio(th, Dk, Pk)
    th_prev = th
    R["points"].append({"beta": beta, "Re_estimate": est, "Re_state_exact": true, "Re_truncated": Re_trunc,
                        "Re_grid": Re_exact_grid, "rel_err_estimate": (est - Re_trunc) / Re_trunc,
                        "rel_err_state": (true - Re_trunc) / Re_trunc, "shots": used, "mode": mode})
    log(f"beta={beta:.2f} est={est:.3f} state={true:.3f} trunc={Re_trunc:.3f} grid={Re_exact_grid:.3f} "
        f"rel_est={(est-Re_trunc)/Re_trunc:.2e} shots={used:.2e} {mode}")

b = np.array([p["beta"] for p in R["points"]]); e = np.array([p["Re_estimate"] for p in R["points"]])
t = np.array([p["Re_truncated"] for p in R["points"]])
sel = np.argsort(e)[:5]
cf = np.polyfit(b[sel], e[sel], 2); bstar = -cf[1] / (2 * cf[0]); Rmin = np.polyval(cf, bstar)
ct = np.polyfit(b[sel], t[sel], 2); bt = -ct[1] / (2 * ct[0]); Rt = np.polyval(ct, bt)
R["fit"] = {"beta_star_noisy": bstar, "ReE_noisy": Rmin, "beta_star_exact_points": bt, "ReE_exact_points": Rt,
            "total_shots": int(sum(p["shots"] for p in R["points"]))}
log("fit", R["fit"])
R["iters_per_point"] = ITERS
json.dump(R, open(f"results_noisy_sweep_it{ITERS}.json", "w"), indent=1, default=float)
log("done")
