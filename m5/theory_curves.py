"""Data for the theory curves in Fig. 3 and Supplementary Fig. 6.

Truncation error of the one-dimensional spectral register and the bound of Proposition 2 (Fig. 3c, Supplementary Fig. 6b).
Variances of the dissipation and production estimators and the sine-basis split term (Fig. 3a).
Writes m5/results_theory.json.
"""
import sys, json
sys.path.insert(0, ".")
import numpy as np, scipy.linalg as la
from qstab import grid, energy_operators, energy_ReE_beta, base_flow, d2_dirichlet, clamped_basis, dst1_matrix
from duct2d import Duct

BETA = {"couette": 1.5584161738638447, "poiseuille": 2.043710799921921}
R = {}

def gs(D, P, Re):
    w, V = la.eigh(D / Re + P)
    return w[0], V[:, 0]

# ---------------- P2: truncation bound in the 1D spectral register
R["truncation_bound"] = {}
for flow in ["couette", "poiseuille"]:
    n = 8; beta = BETA[flow]
    N, h, y = grid(n)
    D, P = [m.toarray() for m in energy_operators(n, flow, beta)]
    S = dst1_matrix(N)
    k = np.arange(1, N + 1)
    lam = (4.0 / h ** 2) * np.sin(k * np.pi / (2 * (N + 1))) ** 2
    L = -d2_dirichlet(N, h).toarray()
    w2, V2 = clamped_basis(N, h, extra=2 * beta ** 2 * L + beta ** 4 * np.eye(N))
    T = la.block_diag(S.T, V2)
    dd = np.concatenate([beta ** 2 + lam, w2 / beta ** 2])
    Ps = T.T @ P @ T
    mu, X = la.eigh(Ps, np.diag(dd))
    ReE = 1 / mu[-1]; c = X[:, -1]; c = c / np.sqrt(c @ (dd * c))
    rows = []
    for r in range(1, 7):
        K = 2 ** r
        idx = np.concatenate([np.arange(K), N + np.arange(K)])
        muK = la.eigh(Ps[np.ix_(idx, idx)], np.diag(dd[idx]), eigvals_only=True)
        ReK = 1 / muK[-1]
        mask = np.ones(2 * N, bool); mask[idx] = False
        e = np.where(mask, c, 0.0)
        eps2 = e @ (dd * e)
        q = e @ (dd * e) - ReE * (e @ Ps @ e)   # optimum of P x = mu D x has <P> > 0: H uses -P here
        exact_pred = ReE * q / (1 - eps2 - q)
        rows.append({"r": r, "qubits": r + 1, "rel_err": (ReK - ReE) / ReE, "eps2": eps2, "q": q,
                     "identity_pred": exact_pred / ReE, "bound_2eps2": 2 * eps2 / (1 - 3 * eps2)})
    R["truncation_bound"][flow] = rows
    for rr in rows:
        print(flow, rr["r"], f"err {rr['rel_err']:.3e}  identity(proj) {rr['identity_pred']:.3e}  bound {rr['bound_2eps2']:.3e}  eps2 {rr['eps2']:.2e}")

# ---------------- P3: variance bounds
R["variance"] = {}
for flow in ["couette", "poiseuille"]:
    beta = BETA[flow]; rows = []
    for n in range(4, 12):
        N, h, y = grid(n)
        D, P = energy_operators(n, flow, beta)
        ReE, x = energy_ReE_beta(n, flow, beta, return_vec=True)
        x = x / np.linalg.norm(x); x[N:] *= -1   # flip v so that <P> < 0 (ground state of D/Re + P)
        Pd = P.toarray() if N <= 1024 else None
        _, Up, _ = base_flow(flow, y)
        normP = np.max(np.abs(Up)) / 2
        Dx = D @ x
        mD = x @ Dx; mP = -(x @ (P @ x))
        sigD_bound = np.linalg.norm(Dx) / ReE        # sigma of D/Re outcome <= ||D x||/Re = ||P x||
        # exact clamp2 sigma of D/Re (eigenbasis of D): sqrt(||Dx||^2 - <D>^2)/Re
        sigD = np.sqrt(max(Dx @ Dx - mD ** 2, 0)) / ReE
        u, v = x[:N], x[N:]
        sigP = np.sqrt(np.sum((Up / 2) ** 2 * (u ** 2 + v ** 2)) - mP ** 2)
        shots_ratio = ((sigD / (mD / ReE) + sigP / mP) / 0.01) ** 2
        shots_bound = (2 * normP / mP / 0.01) ** 2
        # sine-basis split of the v dissipation: B = 2 h^-4 P_b / beta^2
        Bx = np.zeros(N); Bx[0] = 2 * v[0] / h ** 4 / beta ** 2; Bx[-1] = 2 * v[-1] / h ** 4 / beta ** 2
        normBx = np.linalg.norm(Bx) / ReE           # in units of D/Re
        rows.append({"n": n, "N": N, "ReE": ReE, "normP": normP, "mean_P": mP, "sigma_D": sigD, "sigma_D_bound": sigD_bound,
                     "sigma_P": sigP, "shots_ratio_1pct": shots_ratio, "shots_bound_1pct": shots_bound,
                     "normBx": normBx, "normBx_h32": normBx * h ** 1.5})
    R["variance"][flow] = rows
    for rr in rows:
        print(flow, rr["n"], f"sigD {rr['sigma_D']:.3f} <= {rr['sigma_D_bound']:.3f} <= ||P|| {rr['normP']:.3f};  sigP {rr['sigma_P']:.3f};"
              f" shots {rr['shots_ratio_1pct']:.3g} <= {rr['shots_bound_1pct']:.3g};  ||Bx|| {rr['normBx']:.4g}  *h^1.5 {rr['normBx_h32']:.4f}")
json.dump(R, open("./m5/results_theory.json", "w"), indent=1, default=float)
