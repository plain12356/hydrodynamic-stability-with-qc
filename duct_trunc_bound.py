"""Proposition 2 bound for the duct tensor-product register (64^2-type grid, form F1).
eps^2 = e^T D e with e = x* - Pi x*, Pi the D-orthogonal projector onto the register subspace, x*^T D x* = 1.
kappa = 1 + Re_E |lambda_min(Gamma)|, computed from the pencil (lambda_min(Gamma) = smallest eigenvalue of P x = mu D x)."""
import json, numpy as np, scipy.linalg as la, scipy.sparse.linalg as spla, time
from duct2d import Duct
from qstab import dst1_matrix, clamped_basis
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
out = {}
for n in [6]:
    d = Duct(n, n, 1.0)
    D, P = d.pencil(1)
    ReE, x = d.ReE(1, return_vec=True, sigma_guess=1 / 45)
    x = x / np.sqrt(x @ (D @ x))
    mu_min = spla.eigsh(P, k=1, M=D, sigma=-1 / 45, which="LM", tol=1e-12)[0][0]
    kappa = 1 + ReE * abs(mu_min)
    log("grid", d.Ny, "ReE", ReE, "mu_max", 1 / ReE, "mu_min", mu_min, "kappa", kappa)
    Sy = dst1_matrix(d.Ny).T
    _, By = clamped_basis(d.Ny, d.hy)
    NN = d.Ny * d.Nz
    Dx = D @ x
    rows = []
    for r in range(1, min(n, 5) + 1):
        K1 = 2 ** r
        Bu = np.kron(Sy[:, :K1], Sy[:, :K1]); Bp = np.kron(By[:, :K1], By[:, :K1])
        V = np.zeros((2 * NN, 2 * K1 * K1)); V[:NN, :K1 * K1] = Bu; V[NN:, K1 * K1:] = Bp
        DV = D @ V
        G = V.T @ DV
        c = la.solve(G, V.T @ Dx, assume_a="pos")
        e = x - V @ c
        eps2 = float(e @ (D @ e))
        Pk = V.T @ (P @ V)
        ReK = 1 / la.eigh(Pk, G, eigvals_only=True)[-1]
        err = (ReK - ReE) / ReE
        den = 1 - (1 + kappa) * eps2
        bound = kappa * eps2 / den if den > 0 else float("nan")
        rows.append({"r_per_dir": r, "qubits": 1 + 2 * r, "eps2": eps2, "rel_err": err, "bound": bound,
                     "bound_over_err": bound / err if err > 0 else None})
        log(r, 1 + 2 * r, f"eps2={eps2:.3e} err={err:.3e} bound={bound:.3e}")
    out[f"n{n}"] = {"N": d.Ny, "ReE_F1": ReE, "mu_min": mu_min, "kappa": kappa, "rows": rows}
json.dump(out, open("m5/results_duct_trunc_bound.json", "w"), indent=1, default=float)
