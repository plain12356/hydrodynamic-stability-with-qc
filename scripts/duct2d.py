"""2D test case: energy stability of laminar flow in a rectangular duct, streamwise-independent modes.

Cross-section y in (-1, 1), z in (-A, A) (A >= 1, so the half-height is 1); base flow U(y, z) from
-Lap U = const with U = 0 on the walls, normalised to centreline velocity 1. Re = U_c H / nu.
Perturbation (u, v, w)(y, z) with alpha = 0: continuity v_y + w_z = 0, so v = psi_z, w = -psi_y with psi
clamped (psi = d_n psi = 0) on all walls.

  dissipation  D = int |grad u|^2 + int |grad v|^2 + |grad w|^2
  production   -P = int u (U_y v + U_z w) = u^T [diag(U_y) D_z - diag(U_z) D_y] psi
  Re_E = 1 / max (-P/D)      (same structure as the 1D problem)

Two discretisations of the psi dissipation (both second order):
  F1  13-point clamped biharmonic: D4c_y (x) I + I (x) D4c_z + 2 D2_y (x) D2_z
  F2  velocity isometry: (v, w) = G psi with G = [D_z; -D_y], D_psi = G^T (-Lap (x) I_2) G
F2 is the one a quantum register would use: G Psi maps energy-orthonormal psi modes isometrically to
velocities, so production and dissipation are both measured on (u, v, w) in position / sine bases.
Reference: Boeck, Brynjell-Rahkola & Duguet, JFM 987 A33 (2024): square duct alpha = 0, Re_E = 78.5.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
from qstab import d2_dirichlet, d4_clamped, dst1_matrix


def grid1(n, L):
    N = 2 ** n
    h = 2.0 * L / (N + 1)
    return N, h, -L + h * np.arange(1, N + 1)


def d1_central(N, h):
    e = np.ones(N - 1)
    return sp.diags([-e, e], [-1, 1], format="csr") / (2 * h)


class Duct:
    def __init__(self, ny, nz, A=1.0):
        self.Ny, self.hy, self.y = grid1(ny, 1.0)
        self.Nz, self.hz, self.z = grid1(nz, A)
        Ny, Nz = self.Ny, self.Nz
        Iy, Iz = sp.identity(Ny, format="csr"), sp.identity(Nz, format="csr")
        self.D2y, self.D2z = d2_dirichlet(Ny, self.hy), d2_dirichlet(Nz, self.hz)
        self.Lap = (sp.kron(self.D2y, Iz) + sp.kron(Iy, self.D2z)).tocsc()
        U = spla.spsolve(-self.Lap, np.ones(Ny * Nz))
        self.U = U / U.max()                       # discrete max ~ centreline (grid symmetric)
        self.Dy = sp.kron(d1_central(Ny, self.hy), Iz).tocsr()
        self.Dz = sp.kron(Iy, d1_central(Nz, self.hz)).tocsr()
        self.Uy, self.Uz = self.Dy @ self.U, self.Dz @ self.U
        self.Gp = (sp.diags(self.Uy) @ self.Dz - sp.diags(self.Uz) @ self.Dy).tocsr()   # u^T Gp psi = -P
        self.G = sp.vstack([self.Dz, -self.Dy]).tocsr()                                 # psi -> (v, w)
        self.Du = (-self.Lap).tocsr()
        self.Dpsi1 = (sp.kron(d4_clamped(Ny, self.hy), Iz) + sp.kron(Iy, d4_clamped(Nz, self.hz))
                      + 2 * sp.kron(self.D2y, self.D2z)).tocsr()
        self.Dpsi2 = (self.G.T @ sp.block_diag([-self.Lap, -self.Lap]) @ self.G).tocsr()
        self.Epsi = (self.G.T @ self.G).tocsr()    # kinetic energy of (v, w) from psi

    def pencil(self, form):
        Dpsi = self.Dpsi1 if form == 1 else self.Dpsi2
        D = sp.block_diag([self.Du, Dpsi], format="csc")
        P = sp.bmat([[None, self.Gp / 2], [self.Gp.T / 2, None]], format="csc")
        return D, P

    def ReE(self, form=2, return_vec=False, sigma_guess=None):
        D, P = self.pencil(form)
        n = D.shape[0]
        if n <= 2500:
            mu, X = la.eigh(P.toarray(), D.toarray(), subset_by_index=[n - 1, n - 1])
            mu, x = mu[0], X[:, 0]
        else:
            if sigma_guess is None:
                mu, X = spla.eigsh(P, k=1, M=D, which="LA", tol=1e-10, maxiter=20000)
            else:   # shift-invert on the pencil near the expected 1/Re_E
                mu, X = spla.eigsh(P, k=1, M=D, sigma=sigma_guess, which="LM", tol=1e-12)
            mu, x = mu[0], X[:, 0]
        return (1 / mu, x) if return_vec else 1 / mu


if __name__ == "__main__":
    import json, time
    T0 = time.time()
    log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
    R = {"square": [], "aspect": []}
    for n in range(3, 8):
        d = Duct(n, n, 1.0)
        row = {"n": n, "N": d.Ny}
        for form in (1, 2):
            row[f"ReE_F{form}"] = d.ReE(form, sigma_guess=1 / 78.5)
        R["square"].append(row)
        log("square", row)
    for A, ny in [(2, 5), (4, 5), (8, 5), (2, 6), (4, 6)]:
        nz = ny + int(np.log2(A))
        d = Duct(ny, nz, float(A))
        Re2 = d.ReE(2, sigma_guess=1 / 60)
        R["aspect"].append({"A": A, "ny": ny, "nz": nz, "ReE_F2": Re2})
        log("aspect", A, ny, nz, Re2)
    json.dump(R, open("results_duct.json", "w"), indent=1)
    log("done")
