"""Milestone 2, second pass: spectral-space ansatz.

The circuit prepares the field's coefficients in each component's own operator eigenbasis
(u: sine basis = eigenbasis of beta^2 + L; v: eigenbasis of the clamped v-viscous operator).
Acting only on the r least-significant spectral qubits restricts the state to the lowest K = 2^r modes,
so the number of variational qubits is r + 1 (component) whatever the grid size n.
In this representation the dissipation D is diagonal (measured in the computational basis);
the production Pm needs the inverse transforms (then position Z, component X).

Also: position-space hardware-efficient results (parsed from vqe_m2.log), MPS truncation baseline,
and the finite-shot estimator study. Writes results_vqe.json.
"""
import json, re, time
import numpy as np
from scipy.optimize import minimize
import scipy.linalg as la
from qstab import *

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
S1 = json.load(open("summary.json"))
BETA = {"couette": S1["beta_couette"], "poiseuille": S1["beta_poiseuille"]}
rng = np.random.default_rng(11)

src = open("vqe_m2.py").read().split('R = {"vqe"')[0]
ns = {}
exec(src, ns)                                   # circuit simulator, RatioObjective, mps_truncate
circuit, RatioObjective, mps_truncate = ns["circuit"], ns["RatioObjective"], ns["mps_truncate"]


def spectral_problem(n, flow, beta):
    N, h, y = grid(n)
    Dmat, Pm = energy_operators(n, flow, beta)
    S = dst1_matrix(N)
    k = np.arange(1, N + 1)
    lam = (4.0 / h ** 2) * np.sin(k * np.pi / (2 * (N + 1))) ** 2
    L = -d2_dirichlet(N, h).toarray()
    w2, V2 = clamped_basis(N, h, extra=2 * beta ** 2 * L + beta ** 4 * np.eye(N))
    T = la.block_diag(S.T, V2)                   # x = T c
    d = np.concatenate([beta ** 2 + lam, w2 / beta ** 2])
    Pspec = T.T @ Pm.toarray() @ T
    # sanity: T^T D T is diagonal
    off = np.abs(T.T @ Dmat.toarray() @ T - np.diag(d)).max() / d.max()
    return d, Pspec, T, off


def truncated(d, Pspec, N, r):
    K = 2 ** r
    idx = np.concatenate([np.arange(K), N + np.arange(K)])
    return np.diag(d[idx]), Pspec[np.ix_(idx, idx)]


def vqe(Dk, Pk, m, L, restarts=6, warm=None):
    obj = RatioObjective(Dk, Pk, m, L)
    best = None
    inits = [rng.uniform(-np.pi, np.pi, obj.np) * 0.5 for _ in range(restarts)]
    if warm is not None:
        inits.insert(0, warm)
    for th0 in inits:
        res = minimize(obj.value_grad, th0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-12})
        if res.fun < 0 and (best is None or res.fun < best.fun):
            best = res
    return best


R = {"spectral_truncation": {}, "spectral_vqe": {}, "position_vqe": {}, "mps": {}, "shots": {}}

# ---------------------------------------------------------------- spectral truncation vs grid size
for flow in ["couette", "poiseuille"]:
    beta = BETA[flow]
    rows = []
    for n in [6, 8, 10]:
        N = 2 ** n
        ReE = energy_ReE_beta(n, flow, beta)
        d, Pspec, T, off = spectral_problem(n, flow, beta)
        for r in range(1, 7):
            Dk, Pk = truncated(d, Pspec, N, r)
            mu = la.eigh(Pk, Dk, eigvals_only=True)[-1]
            rows.append({"n": n, "r": r, "qubits": r + 1, "ReK": 1 / mu, "ReE": ReE, "rel_err": (1 / mu - ReE) / ReE})
        log("trunc", flow, n, "offdiag", f"{off:.1e}", [f"{x['rel_err']:.1e}" for x in rows if x["n"] == n])
    R["spectral_truncation"][flow] = rows

# ---------------------------------------------------------------- spectral VQE (grid n = 10, i.e. 1024 points)
for flow in ["couette", "poiseuille"]:
    beta = BETA[flow]
    n = 10; N = 2 ** n
    ReE = energy_ReE_beta(n, flow, beta)
    d, Pspec, T, _ = spectral_problem(n, flow, beta)
    rows = []
    for r in [2, 3, 4]:
        m = r + 1
        Dk, Pk = truncated(d, Pspec, N, r)
        ReK = 1 / la.eigh(Pk, Dk, eigvals_only=True)[-1]
        warm = None
        for Ld in range(1, 9):
            best = vqe(Dk, Pk, m, Ld, restarts=6 if Ld < 3 else 3, warm=warm)
            Re_v = 1 / (-best.fun)
            rows.append({"r": r, "qubits": m, "L": Ld, "params": (Ld + 1) * m, "cnots": Ld * (m - 1),
                         "Re": Re_v, "ReK": ReK, "ReE": ReE, "rel_err_vs_grid": (Re_v - ReE) / ReE,
                         "rel_err_vs_truncation": (Re_v - ReK) / ReK})
            log("specVQE", flow, r, Ld, f"Re={Re_v:.6f} ReK={ReK:.6f} ReE={ReE:.6f} relK={(Re_v-ReK)/ReK:.1e}")
            warm = np.concatenate([best.x, np.zeros(m)])
            if (Re_v - ReK) / ReK < 1e-7:
                break
    R["spectral_vqe"][flow] = {"n": n, "rows": rows}

# ---------------------------------------------------------------- position-space HEA results (from the first pass)
pat = re.compile(r"vqe (\w+) (\d+) (\d+) Re=([\d.]+) exact=([\d.]+) rel=([\d.e+-]+) F=([\d.]+)")
pos = []
for line in open("vqe_m2.log"):
    mm = pat.search(line)
    if mm:
        fl, n, Ld, Re_v, ReE, rel, F = mm.groups()
        pos.append({"flow": fl, "n": int(n), "qubits": int(n) + 1, "L": int(Ld), "params": (int(Ld) + 1) * (int(n) + 1),
                    "Re": float(Re_v), "ReE": float(ReE), "rel_err": float(rel), "fidelity": float(F)})
R["position_vqe"] = pos

# ---------------------------------------------------------------- MPS truncation baseline (position space)
for flow in ["couette", "poiseuille"]:
    beta = BETA[flow]
    rows = []
    for n in [5, 6, 7, 10]:
        Dmat, Pm = energy_operators(n, flow, beta)
        D, P = Dmat.toarray(), Pm.toarray()
        ReE, x = energy_ReE_beta(n, flow, beta, return_vec=True)
        x = x / np.linalg.norm(x)
        for chi in [2, 3, 4, 5, 6, 8]:
            v, npar = mps_truncate(x, chi)
            pv = float(v @ P @ v)
            Re_m = float(v @ D @ v) / pv if pv > 0 else float("inf")
            rows.append({"n": n, "chi": chi, "params": npar, "rel_err": (Re_m - ReE) / ReE,
                         "infidelity": 1 - float(abs(v @ x) ** 2)})
        log("mps", flow, n, [(r_["chi"], f"{r_['rel_err']:.1e}", f"{r_['infidelity']:.1e}") for r_ in rows if r_["n"] == n])
    R["mps"][flow] = rows

# ---------------------------------------------------------------- finite-shot estimator Re_hat = D_hat / P_hat
for flow in ["couette", "poiseuille"]:
    beta = BETA[flow]
    rows = []
    for n in range(4, 11):
        N, h, y = grid(n)
        _, Up, _ = base_flow(flow, y)
        ReE, x = energy_ReE_beta(n, flow, beta, return_vec=True)
        x = x / np.linalg.norm(x)
        u, v = x[:N], x[N:]
        pv_ = np.concatenate([Up / 2, -Up / 2])
        pr = np.concatenate([np.abs(u + v) ** 2 / 2, np.abs(u - v) ** 2 / 2])
        Pmean = pr @ pv_; Psig = np.sqrt(pr @ pv_ ** 2 - Pmean ** 2)
        k = np.arange(1, N + 1)
        lam = (4.0 / h ** 2) * np.sin(k * np.pi / (2 * (N + 1))) ** 2
        S = dst1_matrix(N)
        uh, vh = S @ u, S @ v
        dv1 = np.concatenate([beta ** 2 + lam, (lam + beta ** 2) ** 2 / beta ** 2])
        dp1 = np.concatenate([np.abs(uh) ** 2, np.abs(vh) ** 2])
        m1 = dp1 @ dv1; s1 = np.sqrt(dp1 @ dv1 ** 2 - m1 ** 2)
        cb = 2.0 / (h ** 4 * beta ** 2); pb = np.abs(v[0]) ** 2 + np.abs(v[-1]) ** 2
        Dm_s, Ds_s = m1 + cb * pb, s1 + cb * np.sqrt(pb * (1 - pb))
        Lm = -d2_dirichlet(N, h).toarray()
        w2, V2 = clamped_basis(N, h, extra=2 * beta ** 2 * Lm + beta ** 4 * np.eye(N))
        v2 = V2.T @ v
        dv2 = np.concatenate([beta ** 2 + lam, w2 / beta ** 2])
        dp2 = np.concatenate([np.abs(uh) ** 2, np.abs(v2) ** 2])
        Dm_c = dp2 @ dv2; Ds_c = np.sqrt(dp2 @ dv2 ** 2 - Dm_c ** 2)
        sh = lambda rel, Ds, Dm: ((Ds / abs(Dm) + Psig / abs(Pmean)) / rel) ** 2
        row = {"n": n, "ReE": ReE, "Re_from_settings": Dm_c / Pmean,
               "shots_1pct_sine": sh(1e-2, Ds_s, Dm_s), "shots_1pct_clamped": sh(1e-2, Ds_c, Dm_c),
               "shots_0p1pct_clamped": sh(1e-3, Ds_c, Dm_c)}
        if n == 6:
            tot = int(row["shots_1pct_clamped"])
            a, b = Ds_c / Dm_c, Psig / abs(Pmean)
            nD, nP = int(tot * a / (a + b)), int(tot * b / (a + b))
            est = np.array([rng.choice(dv2, size=nD, p=dp2 / dp2.sum()).mean() /
                            rng.choice(pv_, size=nP, p=pr / pr.sum()).mean() for _ in range(400)])
            row["mc_check"] = {"shots": tot, "mean": float(est.mean()), "rel_std": float(est.std() / ReE)}
        rows.append(row)
        log("shots", flow, n, {k_: (f"{v_:.4g}" if isinstance(v_, float) else v_) for k_, v_ in row.items()})
    R["shots"][flow] = rows

json.dump(R, open("results_vqe.json", "w"), indent=1, default=float)
log("done")
