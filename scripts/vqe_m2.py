"""Milestone 2, first pass: variational energy-stability Reynolds number on 6-8 qubits.

Variational principle (energy method): for any trial field x,  Re(x) = <x|D|x> / <x|Pm|x>  >=  Re_E
whenever <x|Pm|x> > 0, with equality at the optimal field. So every circuit state gives an upper bound.

  * ansatz: real-amplitude circuit, (L+1) layers of RY on m = n+1 qubits, CNOT ladder between layers
    (qubit 0 = component qubit, then position bits MSB -> LSB)
  * optimiser: L-BFGS-B with exact parameter-shift gradients (batched statevector), random restarts
    plus layer-by-layer warm starts
  * baseline: best chi-MPS obtained by SVD truncation of the exact optimal field (an upper bound on
    the optimal chi-MPS error), parameter count sum_k 2 chi_{k-1} chi_k
  * finite shots: delta-method variance of Re_hat = D_hat / P_hat for the Milestone-1 sine scheme and the
    clamped-basis scheme, checked by Monte Carlo at one point
Writes results_vqe.json.
"""
import json, time
import numpy as np
from scipy.optimize import minimize
from qstab import *

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
S1 = json.load(open("summary.json"))
BETA = {"couette": S1["beta_couette"], "poiseuille": S1["beta_poiseuille"]}
rng = np.random.default_rng(7)


# ------------------------------------------------------------------ batched real statevector simulator
def apply_ry(psi, q, theta, m):
    """psi: (B, 2^m) real; theta: (B,). RY on qubit q (0 = most significant)."""
    B = psi.shape[0]
    p = psi.reshape(B, 2 ** q, 2, 2 ** (m - q - 1))
    c, s = np.cos(theta / 2)[:, None, None], np.sin(theta / 2)[:, None, None]
    a0, a1 = p[:, :, 0, :], p[:, :, 1, :]
    out = np.empty_like(p)
    out[:, :, 0, :] = c * a0 - s * a1
    out[:, :, 1, :] = s * a0 + c * a1
    return out.reshape(B, -1)


def apply_cnot(psi, ctrl, tgt, m):
    B = psi.shape[0]
    p = psi.reshape((B,) + (2,) * m).copy()
    idx = [slice(None)] * (m + 1)
    idx[ctrl + 1] = 1
    sub = p[tuple(idx)]                       # control = 1 block
    t_axis = tgt if tgt < ctrl else tgt - 1   # target axis inside sub (after removing ctrl axis), +1 for batch
    p[tuple(idx)] = np.flip(sub, axis=t_axis + 1)
    return p.reshape(B, -1)


def circuit(thetas, m, L):
    """thetas: (B, (L+1)*m). Returns states (B, 2^m) from |0...0>."""
    B = thetas.shape[0]
    psi = np.zeros((B, 2 ** m)); psi[:, 0] = 1.0
    k = 0
    for layer in range(L + 1):
        for q in range(m):
            psi = apply_ry(psi, q, thetas[:, k], m); k += 1
        if layer < L:
            for q in range(m - 1):
                psi = apply_cnot(psi, q, q + 1, m)
    return psi


class RatioObjective:
    """f(theta) = - <Pm>/<D>  (minimise);  Re(theta) = 1/(-f)."""

    def __init__(self, D, P, m, L):
        self.D, self.P, self.m, self.L = D, P, m, L
        self.np = (L + 1) * m

    def value_grad(self, th):
        P_ = self.np
        shifts = np.vstack([th, th + np.pi / 2 * np.eye(P_), th - np.pi / 2 * np.eye(P_)])
        psi = circuit(shifts, self.m, self.L)
        eD = np.einsum("bi,bi->b", psi, (self.D @ psi.T).T)
        eP = np.einsum("bi,bi->b", psi, (self.P @ psi.T).T)
        d0, p0 = eD[0], eP[0]
        gD = (eD[1:P_ + 1] - eD[P_ + 1:]) / 2
        gP = (eP[1:P_ + 1] - eP[P_ + 1:]) / 2
        f = -p0 / d0
        g = -(gP * d0 - p0 * gD) / d0 ** 2
        return f, g


def optimise(D, P, m, L, n_restarts=6, warm=None):
    obj = RatioObjective(D, P, m, L)
    best = None
    inits = [rng.uniform(-np.pi, np.pi, obj.np) * 0.5 for _ in range(n_restarts)]
    if warm is not None:
        inits.insert(0, warm)
    for th0 in inits:
        res = minimize(obj.value_grad, th0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 4000, "ftol": 1e-15, "gtol": 1e-11})
        if res.fun < 0 and (best is None or res.fun < best.fun):
            best = res
    return best


def mps_truncate(x, chi):
    """Best (SVD-sweep) MPS approximation with max bond chi; returns vector and parameter count."""
    m = int(round(np.log2(x.size)))
    tensors, rest, left = [], x.reshape(1, -1), 1
    for k in range(m - 1):
        M = rest.reshape(left * 2, -1)
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        r = min(chi, len(s))
        tensors.append(U[:, :r].reshape(left, 2, r))
        rest = s[:r, None] * Vt[:r]
        left = r
    tensors.append(rest.reshape(left, 2, 1))
    v = tensors[0]
    for T in tensors[1:]:
        v = np.tensordot(v, T, axes=([v.ndim - 1], [0]))
    v = v.reshape(-1)
    params = sum(T.size for T in tensors)
    return v / np.linalg.norm(v), params


R = {"vqe": {}, "mps": {}, "shots": {}}
for flow in ["couette"]:                       # the paper uses plane Couette flow on 32 and 64 grid points (Supplementary Fig. 2a)
    beta = BETA[flow]
    R["vqe"][flow], R["mps"][flow] = [], []
    for n in [5, 6]:
        m = n + 1
        Dmat, Pm = energy_operators(n, flow, beta)
        D, P = Dmat.toarray(), Pm.toarray()
        ReE, x = energy_ReE_beta(n, flow, beta, return_vec=True)
        x = x / np.linalg.norm(x)
        warm = None
        for L in range(1, 9):
            best = optimise(D, P, m, L, n_restarts=4 if L > 1 else 8, warm=warm)
            Re_v = 1.0 / (-best.fun)
            psi = circuit(best.x[None, :], m, L)[0]
            fid = float(abs(psi @ x) ** 2)
            R["vqe"][flow].append({"n": n, "m": m, "L": L, "params": (L + 1) * m, "Re": Re_v,
                                   "Re_exact": ReE, "rel_err": (Re_v - ReE) / ReE, "fidelity": fid,
                                   "cnots": L * (m - 1)})
            log("vqe", flow, n, L, f"Re={Re_v:.6f} exact={ReE:.6f} rel={(Re_v-ReE)/ReE:.2e} F={fid:.6f}")
            warm = np.concatenate([best.x, np.zeros(m)])       # layer growth warm start
            if (Re_v - ReE) / ReE < 1e-6:
                break
        for chi in [1, 2, 3, 4, 6]:
            v, npar = mps_truncate(x, chi)
            Re_m = float(v @ D @ v) / float(v @ P @ v) if float(v @ P @ v) > 0 else np.inf
            R["mps"][flow].append({"n": n, "chi": chi, "params": npar, "Re": Re_m,
                                   "rel_err": (Re_m - ReE) / ReE, "fidelity": float(abs(v @ x) ** 2)})
            log("mps", flow, n, chi, npar, f"rel={(Re_m-ReE)/ReE:.2e}")

# ------------------------------------------------------------------ finite-shot estimator of Re_E at the optimum
# clamped_basis comes from qstab
for flow in ["couette", "poiseuille"]:
    beta = BETA[flow]
    rows = []
    for n in range(4, 11):
        N, h, y = grid(n)
        _, Up, _ = base_flow(flow, y)
        ReE, x = energy_ReE_beta(n, flow, beta, return_vec=True)
        x = x / np.linalg.norm(x)
        u, v = x[:N], x[N:]
        # P from strain setting (+-U'/2 values), same in both schemes
        pp, pm = np.abs(u + v) ** 2 / 2, np.abs(u - v) ** 2 / 2
        pv, pr = np.concatenate([Up / 2, -Up / 2]), np.concatenate([pp, pm])
        Pmean = pr @ pv; Psig = np.sqrt(pr @ pv ** 2 - Pmean ** 2)
        k = np.arange(1, N + 1)
        lam = (4.0 / h ** 2) * np.sin(k * np.pi / (2 * (N + 1))) ** 2
        S = dst1_matrix(N)
        uh, vh = S @ u, S @ v
        # sine scheme: D = sine-diagonal part + boundary part (two settings)
        dv1 = np.concatenate([beta ** 2 + lam, (lam + beta ** 2) ** 2 / beta ** 2])
        dp1 = np.concatenate([np.abs(uh) ** 2, np.abs(vh) ** 2])
        m1 = dp1 @ dv1; s1 = np.sqrt(dp1 @ dv1 ** 2 - m1 ** 2)
        cb = 2.0 / (h ** 4 * beta ** 2); pb = np.abs(v[0]) ** 2 + np.abs(v[-1]) ** 2
        mb, sb = cb * pb, cb * np.sqrt(pb * (1 - pb))
        Dmean_sine, Dsig_sine = m1 + mb, s1 + sb
        # clamped scheme: one controlled setting gives D directly
        L_ = -d2_dirichlet(N, h).toarray()
        w2, V2 = clamped_basis(N, h, extra=2 * beta ** 2 * L_ + beta ** 4 * np.eye(N))
        v2 = V2.T @ v
        dv2 = np.concatenate([beta ** 2 + lam, w2 / beta ** 2])
        dp2 = np.concatenate([np.abs(uh) ** 2, np.abs(v2) ** 2])
        Dmean_cl = dp2 @ dv2; Dsig_cl = np.sqrt(dp2 @ dv2 ** 2 - Dmean_cl ** 2)
        Re_check = Dmean_cl / Pmean

        def shots_for(rel, Ds, Dm, Ps, Pm_):
            # Var(Re_hat)/Re^2 = Ds^2/(nD Dm^2) + Ps^2/(nP Pm^2); optimal split nD:nP = (Ds/Dm):(Ps/Pm)
            a, b = Ds / abs(Dm), Ps / abs(Pm_)
            return (a + b) ** 2 / rel ** 2

        row = {"n": n, "ReE": ReE, "Re_from_settings": Re_check,
               "shots_1pct_sine": shots_for(1e-2, Dsig_sine, Dmean_sine, Psig, Pmean),
               "shots_1pct_clamped": shots_for(1e-2, Dsig_cl, Dmean_cl, Psig, Pmean),
               "shots_0p1pct_clamped": shots_for(1e-3, Dsig_cl, Dmean_cl, Psig, Pmean)}
        # Monte-Carlo check of the clamped estimator at the 1% budget
        if n == 6:
            tot = int(row["shots_1pct_clamped"])
            a, b = Dsig_cl / Dmean_cl, Psig / abs(Pmean)
            nD, nP = int(tot * a / (a + b)), int(tot * b / (a + b))
            est = []
            for _ in range(400):
                dsamp = rng.choice(dv2, size=nD, p=dp2 / dp2.sum())
                psamp = rng.choice(pv, size=nP, p=pr / pr.sum())
                est.append(dsamp.mean() / psamp.mean())
            est = np.array(est)
            row["mc_check"] = {"shots": tot, "mean": float(est.mean()), "rel_std": float(est.std() / ReE)}
        rows.append(row)
        log("shots", flow, n, {k_: (f"{v_:.3g}" if isinstance(v_, float) else v_) for k_, v_ in row.items()})
    R["shots"][flow] = rows

json.dump(R, open("results_vqe.json", "w"), indent=1, default=float)
log("done")
