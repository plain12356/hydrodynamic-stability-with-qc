"""Tensor-product spectral register for the duct: u in sine_y (x) sine_z, psi in beam_y (x) beam_z
(1D clamped eigenbases), truncated to K_y x K_z = 2^ry x 2^rz modes, i.e. 1 + ry + rz qubits.
Galerkin Re_K = 1/mu_max(B^T P B, B^T D B) with F1 (compact) operators. Compared with sorted Stokes modes."""
import json, numpy as np, scipy.linalg as la, time
from duct2d import Duct
from qstab import dst1_matrix, d4_clamped, clamped_basis
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
out = {}
for n in [5, 6]:
    d = Duct(n, n, 1.0)
    ReE = d.ReE(1, sigma_guess=1/45)
    D, P = d.pencil(1)
    Sy = dst1_matrix(d.Ny).T                 # columns = sine modes, ascending
    _, By = clamped_basis(d.Ny, d.hy)        # columns = clamped beam modes, ascending
    NN = d.Ny * d.Nz
    rows = []
    for r in range(1, min(n, 5) + 1):
        K1 = 2 ** r
        Bu = np.kron(Sy[:, :K1], Sy[:, :K1])
        Bp = np.kron(By[:, :K1], By[:, :K1])
        Bfull = np.zeros((2 * NN, 2 * K1 * K1)); Bfull[:NN, :K1*K1] = Bu; Bfull[NN:, K1*K1:] = Bp
        Dk = Bfull.T @ (D @ Bfull); Pk = Bfull.T @ (P @ Bfull)
        mu = la.eigh(Pk, Dk, eigvals_only=True)[-1]
        rows.append({"r_per_dir": r, "qubits": 1 + 2 * r, "modes_per_component": K1 * K1,
                     "ReK": 1 / mu, "rel_err": (1 / mu - ReE) / ReE})
    out[f"n{n}"] = {"ReE_F1": ReE, "rows": rows}
    log(n, f"{ReE:.4f}", [(x["qubits"], x["modes_per_component"], f"{x['rel_err']:.1e}") for x in rows])
json.dump(out, open("results_duct_trunc_tensor.json", "w"), indent=1, default=float)
