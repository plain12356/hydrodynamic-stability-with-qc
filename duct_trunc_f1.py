"""Diagnose slow 2D truncation: compare Stokes bases from F2 (wide central-difference curl) and F1
(compact 13-point biharmonic with compact Laplacian energy norm)."""
import json, numpy as np, scipy.linalg as la, time
from duct2d import Duct
from qstab import dst1_matrix
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
def sine2(d):
    Sy, Sz = dst1_matrix(d.Ny), dst1_matrix(d.Nz)
    ky, kz = np.arange(1, d.Ny + 1), np.arange(1, d.Nz + 1)
    ly = (4 / d.hy ** 2) * np.sin(ky * np.pi / (2 * (d.Ny + 1))) ** 2
    lz = (4 / d.hz ** 2) * np.sin(kz * np.pi / (2 * (d.Nz + 1))) ** 2
    return np.kron(Sy, Sz), (ly[:, None] + lz[None, :]).ravel()
out = {}
for n in [5, 6]:
    d = Duct(n, n, 1.0)
    S2, lam = sine2(d); o = np.argsort(lam); Su, lu = S2.T[:, o], lam[o]
    for form, Dpsi, Epsi in [("F1", d.Dpsi1, -d.Lap), ("F2", d.Dpsi2, d.Epsi)]:
        ReE = d.ReE(1 if form == "F1" else 2, sigma_guess=1/45)
        nu, Psi = la.eigh(Dpsi.toarray(), Epsi.toarray() if hasattr(Epsi, "toarray") else Epsi)
        C = Su.T @ (d.Gp @ Psi)
        rows = []
        for r in range(1, 10):
            K = 2 ** r
            if K > len(lu): break
            Dk = np.concatenate([lu[:K], nu[:K]]); s = 1/np.sqrt(Dk)
            Pk = np.zeros((2*K, 2*K)); Pk[:K, K:] = C[:K, :K]/2; Pk[K:, :K] = C[:K, :K].T/2
            ReK = 1/la.eigvalsh(s[:, None]*Pk*s[None, :])[-1]
            rows.append((K, (ReK-ReE)/ReE))
        # where does the exact ground state put its weight? (energy-norm coefficients)
        Re_, x = d.ReE(1 if form == "F1" else 2, return_vec=True, sigma_guess=1/45)
        NN = d.Ny*d.Nz
        cu = Su.T @ x[:NN]; cp = la.solve(Psi, x[NN:])
        w = np.concatenate([cu**2, cp**2]); w /= w.sum()
        out[f"{form}_n{n}"] = {"ReE": ReE, "trunc": rows, "nu_low": nu[:6].tolist()}
        log(form, n, f"ReE={ReE:.4f}", [(K, f"{e:.1e}") for K, e in rows], "lowest nu", np.round(nu[:4], 2))
json.dump(out, open("results_duct_trunc_diag.json", "w"), indent=1, default=float)
