"""2D duct: qubit additivity, velocity-isometry measurement, VQE vs residual-triggered VITE, shot-noise SPSA.

Spectral register: u in the sine (x) sine eigenbasis of -Lap, psi in the energy-orthonormal Stokes basis
(Dpsi2 phi = nu Epsi phi). Coordinates c are orthonormal in the kinetic-energy norm, D is diagonal, and
the lowest K = 2^r modes of each component live on r qubits (+1 component qubit).
Writes results_duct_quantum.json.
"""
import json, time
import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize
from duct2d import Duct
from qstab import dst1_matrix

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
rng = np.random.default_rng(2026)
src = open("vqe_m2.py").read().split('R = {"vqe"')[0]
ns = {}; exec(src, ns)
circuit, RatioObjective = ns["circuit"], ns["RatioObjective"]
R = {}


def sine2(d):
    Sy, Sz = dst1_matrix(d.Ny), dst1_matrix(d.Nz)
    ky, kz = np.arange(1, d.Ny + 1), np.arange(1, d.Nz + 1)
    ly = (4 / d.hy ** 2) * np.sin(ky * np.pi / (2 * (d.Ny + 1))) ** 2
    lz = (4 / d.hz ** 2) * np.sin(kz * np.pi / (2 * (d.Nz + 1))) ** 2
    lam = (ly[:, None] + lz[None, :]).ravel()
    return np.kron(Sy, Sz), lam


def spectral_basis(d):
    S2, lam = sine2(d)
    order = np.argsort(lam)
    Su, lu = S2.T[:, order], lam[order]                       # columns: u modes, ascending
    nu, Psi = la.eigh(d.Dpsi2.toarray(), d.Epsi.toarray())    # Psi^T Epsi Psi = I
    C = Su.T @ (d.Gp @ Psi)
    return lu, nu, Su, Psi, C


def truncated(lu, nu, C, K):
    Dk = np.concatenate([lu[:K], nu[:K]])
    Pk = np.zeros((2 * K, 2 * K))
    Pk[:K, K:] = C[:K, :K] / 2
    Pk[K:, :K] = C[:K, :K].T / 2
    return Dk, Pk


def ReK(Dk, Pk):
    s = 1 / np.sqrt(Dk)
    return 1 / la.eigvalsh(s[:, None] * Pk * s[None, :])[-1]


# ---------------------------------------------------------------- 1. truncation: qubits add over directions?
R["truncation"] = {}
bases = {}
for n in [5, 6]:
    d = Duct(n, n, 1.0)
    ReE = d.ReE(2, sigma_guess=1 / 45)
    lu, nu, Su, Psi, C = spectral_basis(d)
    bases[n] = (d, lu, nu, Su, Psi, C, ReE)
    rows = []
    for r in range(1, 10):
        K = 2 ** r
        if K > len(lu): break
        Re_k = ReK(*truncated(lu, nu, C, K))
        rows.append({"r": r, "qubits": r + 1, "K": K, "ReK": Re_k, "ReE_grid": ReE, "rel_err": (Re_k - ReE) / ReE})
    R["truncation"][f"square_n{n}"] = rows
    log("trunc", n, ReE, [(x["K"], f"{x['rel_err']:.1e}") for x in rows])

# ---------------------------------------------------------------- 2. velocity-isometry measurement vs grid
rows = []
for n in [4, 5, 6, 7]:
    d = Duct(n, n, 1.0)
    ReE, x = d.ReE(2, return_vec=True, sigma_guess=1 / 45)
    NN = d.Ny * d.Nz
    u, psi = x[:NN], x[NN:]
    vw = d.G @ psi
    v, w = vw[:NN], vw[NN:]
    nrm = np.sqrt(u @ u + v @ v + w @ w)
    u, v, w = u / nrm, v / nrm, w / nrm
    g = np.sqrt(d.Uy ** 2 + d.Uz ** 2) + 1e-300
    s = (d.Uy * v + d.Uz * w) / g
    pp, pm = (u + s) ** 2 / 2, (-u + s) ** 2 / 2
    vals = np.concatenate([g / 2, -g / 2]); probs = np.concatenate([pp, pm])
    Pm_ = probs @ vals; Ps = np.sqrt(probs @ vals ** 2 - Pm_ ** 2)
    S2, lam = sine2(d)
    probsD = np.concatenate([(S2 @ u) ** 2, (S2 @ v) ** 2, (S2 @ w) ** 2])
    valsD = np.concatenate([lam, lam, lam])
    Dm = probsD @ valsD; Ds = np.sqrt(probsD @ valsD ** 2 - Dm ** 2)
    shots = ((Ds / Dm + Ps / abs(Pm_)) / 0.01) ** 2
    rows.append({"n": n, "N": d.Ny, "ReE_F2": ReE, "Re_from_settings": Dm / abs(Pm_), "sigma_D": Ds, "D": Dm,
                 "sigma_P": Ps, "P": abs(Pm_), "shots_1pct": shots, "prob_mass_check": float(probs.sum())})
    log("measure2D", rows[-1])
R["measurement_2d"] = rows

# ---------------------------------------------------------------- 3. VQE and residual-triggered VITE (stand-in)
def apply_pauli_rot(psi, q1, q2, theta, m, kind):
    """exp(-i theta/2 * P) for P = Y_q1 Z_q2 ('YZ') or Z_q1 Y_q2 ('ZY'); real orthogonal. psi: (B, 2^m)."""
    B = psi.shape[0]
    p = psi.reshape((B,) + (2,) * m)
    a, b = (q1, q2) if kind == "YZ" else (q2, q1)      # a carries Y, b carries Z
    # (-i Y)_a (x) Z_b : |0>_a -> |1>_a, |1>_a -> -|0>_a ; Z_b sign
    t = np.zeros_like(p)
    idx0 = [slice(None)] * (m + 1); idx1 = list(idx0)
    idx0[a + 1] = 0; idx1[a + 1] = 1
    t[tuple(idx1)] = p[tuple(idx0)]
    t[tuple(idx0)] = -p[tuple(idx1)]
    zsign = np.ones((2,)); zsign[1] = -1
    shape = [1] * (m + 1); shape[b + 1] = 2
    t = t * zsign.reshape(shape)
    c, s_ = np.cos(theta / 2), np.sin(theta / 2)
    out = c.reshape((B,) + (1,) * m) * p + s_.reshape((B,) + (1,) * m) * t
    return out.reshape(B, -1)


def growth_circuit(thetas, m, n_layers):
    """Layer 0: RY on every qubit. Each further layer: YZ and ZY rotations on neighbour pairs, then RY on
    every qubit. Every gate is the identity at theta = 0, so appending a layer leaves the state unchanged."""
    B = thetas.shape[0]
    psi = np.zeros((B, 2 ** m)); psi[:, 0] = 1.0
    k = 0
    for q in range(m):
        psi = ns["apply_ry"](psi, q, thetas[:, k], m); k += 1
    for _ in range(n_layers):
        for q in range(m - 1):
            psi = apply_pauli_rot(psi, q, q + 1, thetas[:, k], m, "YZ"); k += 1
            psi = apply_pauli_rot(psi, q, q + 1, thetas[:, k], m, "ZY"); k += 1
        for q in range(m):
            psi = ns["apply_ry"](psi, q, thetas[:, k], m); k += 1
    return psi


def n_params(m, n_layers):
    return m + n_layers * (2 * (m - 1) + m)


def vite_lambda_min(H, m, theta, n_layers, dtau=0.08, rho_th=0.3, max_steps=3000, tol_var=1e-11, log_growth=None):
    """McLachlan VITE on real states with residual-triggered layer growth. Returns (E, theta, n_layers, steps)."""
    steps = 0
    E_hist = []
    while steps < max_steps:
        P_ = len(theta)
        batch = np.vstack([theta, theta + np.pi * np.eye(P_)])
        states = growth_circuit(batch, m, n_layers)
        psi, J = states[0], 0.5 * states[1:].T                 # d psi / d theta_i = psi(theta + pi e_i) / 2
        Hpsi = H @ psi
        E = psi @ Hpsi
        var = Hpsi @ Hpsi - E ** 2
        M = J.T @ J
        V = J.T @ (Hpsi - E * psi)
        sol, *_ = np.linalg.lstsq(M + 1e-10 * np.eye(P_), V, rcond=1e-10)
        explained = V @ sol
        rho = max(var - explained, 0) / max(var, 1e-300)
        E_hist.append(E)
        if var < tol_var:
            break
        stalled = len(E_hist) > 20 and (E_hist[-20] - E) < 1e-4 * max(abs(E), 1e-3)
        if rho > rho_th and stalled:
            n_layers += 1
            theta = np.concatenate([theta, np.zeros(n_params(m, n_layers) - P_)])
            E_hist = []
            if log_growth is not None:
                log_growth.append({"step": steps, "layers": n_layers, "params": len(theta), "rho": rho, "E": E})
            continue
        theta = theta - dtau * sol
        steps += 1
    return E, theta, n_layers, steps


R["vqe_2d"], R["vite_2d"] = {}, {}
d, lu, nu, Su, Psi, C, ReE6 = bases[6]
for r in [4, 5]:
    K, m = 2 ** r, r + 1
    Dk, Pk = truncated(lu, nu, C, K)
    Re_target = ReK(Dk, Pk)
    # fixed-depth VQE on the ratio <D>/<P> (hardware-efficient RY + CNOT ladder)
    rows, warm, evals = [], None, 0
    for L in range(1, 10):
        obj = RatioObjective(np.diag(Dk), Pk, m, L)
        best = None
        inits = [rng.uniform(-np.pi, np.pi, obj.np) * 0.5 for _ in range(4)]
        if warm is not None: inits.insert(0, warm)
        for th0 in inits:
            res = minimize(obj.value_grad, th0, jac=True, method="L-BFGS-B",
                           options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-12})
            evals += res.nfev * (2 * obj.np + 1)
            if res.fun < 0 and (best is None or res.fun < best.fun): best = res
        Re_v = 1 / (-best.fun)
        rows.append({"L": L, "params": obj.np, "Re": Re_v, "rel_err": (Re_v - Re_target) / Re_target,
                     "circuit_evals_cumulative": evals})
        log("VQE2D", r, L, f"{Re_v:.6f} target {Re_target:.6f} rel {(Re_v-Re_target)/Re_target:.1e}")
        warm = np.concatenate([best.x, np.zeros(m)])
        if (Re_v - Re_target) / Re_target < 1e-6: break
    R["vqe_2d"][f"r{r}"] = {"K": K, "qubits": m, "Re_target": Re_target, "rows": rows}

    # residual-triggered VITE with Re continuation (secant on lambda_min(H(Re)) = 0)
    growth, hist = [], []
    theta, n_layers = rng.normal(0, 0.05, m), 0
    Res = [0.9 * Re_target, 1.1 * Re_target]       # deliberately off by +-10%
    lams, total_steps = [], 0
    for it in range(12):
        Re_c = Res[-1] if it > 0 else Res[0]
        if it == 1: Re_c = Res[1]
        H = np.diag(Dk) / Re_c + Pk
        E, theta, n_layers, st = vite_lambda_min(H, m, theta, n_layers, log_growth=growth)
        total_steps += st
        lams.append(E); hist.append({"Re": Re_c, "lambda_min": E, "layers": n_layers, "params": len(theta), "steps": st})
        log("VITE2D", r, it, f"Re={Re_c:.6f} lam={E:.3e} layers={n_layers} params={len(theta)} steps={st}")
        if it == 0:
            continue
        if it >= 1 and abs(E) < 1e-9:
            break
        # secant update on f(Re) = lambda_min
        Re_new = hist[-1]["Re"] - lams[-1] * (hist[-1]["Re"] - hist[-2]["Re"]) / (lams[-1] - lams[-2])
        Res.append(Re_new)
        if abs(Re_new - hist[-1]["Re"]) < 1e-7 * Re_new:
            break
    Re_vite = hist[-1]["Re"]
    R["vite_2d"][f"r{r}"] = {"K": K, "qubits": m, "Re_target": Re_target, "Re_final": Re_vite,
                             "rel_err": (Re_vite - Re_target) / Re_target, "history": hist, "growth": growth,
                             "total_steps": total_steps, "final_params": len(theta), "final_layers": n_layers}
    log("VITE2D done", r, Re_vite, (Re_vite - Re_target) / Re_target)

# ---------------------------------------------------------------- 4. shot-noise SPSA on the 5-qubit problem
r, K, m = 4, 16, 5
Dk, Pk = truncated(lu, nu, C, K)
Re_target = ReK(Dk, Pk)
NN = d.Ny * d.Nz
Tu = Su[:, :K]                                    # u coefficients -> position
Tvw = (d.G @ Psi[:, :K])                          # psi coefficients -> (v, w), isometric
g = np.sqrt(d.Uy ** 2 + d.Uz ** 2) + 1e-300


def sample_ratio(c, shots):
    cu, cp = c[:K], c[K:]
    # dissipation: spectral register in computational basis
    pD = c ** 2; pD = pD / pD.sum()
    Dhat = rng.choice(Dk, size=shots, p=pD).mean()
    # production: map to velocities, position-controlled rotation, comp X-type basis
    u = Tu @ cu; vw = Tvw @ cp; v, w = vw[:NN], vw[NN:]
    s = (d.Uy * v + d.Uz * w) / g
    probs = np.concatenate([(u + s) ** 2 / 2, (-u + s) ** 2 / 2, (d.Uz * v - d.Uy * w) ** 2 / g ** 2])
    vals = np.concatenate([g / 2, -g / 2, np.zeros(NN)])
    probs = probs / probs.sum()
    Phat = rng.choice(vals, size=shots, p=probs).mean()
    return Dhat, Phat


L = 4
P_ = (L + 1) * m
R["spsa"] = {"K": K, "qubits": m, "L": L, "Re_target": Re_target, "runs": []}
for shots in [2000, 20000]:
    th = rng.uniform(-np.pi, np.pi, P_) * 0.5
    a, cgain, A_ = 0.15, 0.15, 30
    traj = []
    total = 0
    for k in range(600):
        ak, ck = a / (k + 1 + A_) ** 0.602, cgain / (k + 1) ** 0.101
        delta = rng.choice([-1.0, 1.0], size=P_)
        fs = []
        for sgn in (+1, -1):
            c = circuit((th + sgn * ck * delta)[None, :], m, L)[0]
            Dh, Ph = sample_ratio(c, shots)
            fs.append(-abs(Ph) / Dh)
            total += 2 * shots
        gk = (fs[0] - fs[1]) / (2 * ck) * delta
        th = th - ak * gk / max(1.0, np.linalg.norm(gk) * ak / 0.2)     # step clipping
        if k % 25 == 24 or k == 599:
            c = circuit(th[None, :], m, L)[0]
            Re_true = (c @ (Dk * c)) / abs(c @ Pk @ c)
            traj.append({"iter": k + 1, "shots_total": total, "Re_true": Re_true,
                         "rel_err": (Re_true - Re_target) / Re_target})
    c = circuit(th[None, :], m, L)[0]
    Dh, Ph = sample_ratio(c, 10 ** 6)
    R["spsa"]["runs"].append({"shots_per_eval": shots, "trajectory": traj,
                              "final_Re_true": traj[-1]["Re_true"], "final_rel_err": traj[-1]["rel_err"],
                              "final_Re_estimate_1e6": Dh / abs(Ph), "total_shots": total})
    log("SPSA", shots, traj[-1], "estimate(1e6 shots)", Dh / abs(Ph))

json.dump(R, open("results_duct_quantum.json", "w"), indent=1, default=float)
log("done")
