"""Resolvent tier for plane Poiseuille flow (2D Tollmien-Schlichting-type disturbances, beta = 0).

v-equation (Orr-Sommerfeld):  d/dt B v = A v,  B = D2 - a^2,
   A = -i a U B + i a U'' + Re^-1 (D2 - a^2)^2_clamped,   v = v' = 0 at the walls.
Generator L = B^-1 A; kinetic-energy norm E = <v, (a^2 - D2) v> = <v, -B v>.
Resolvent gain at real frequency w:  G(w) = || (z - L)^-1 ||_E,  z = -i w   (peak near w = a c_r).
Variationally: G^-2 = lambda_min( H(z) ),  H(z) = (z - L~)^H (z - L~),  L~ = F L F^-1,  F^T F = -B.

Spectral register: K lowest clamped-beam modes (energy-orthonormalised), Galerkin projection of the FD
operators on a fine grid (n = 9). Reference: the same norm on the full FD grid.
"""
import json, time
import numpy as np
import scipy.linalg as la
from qstab import grid, d2_dirichlet, d4_clamped, base_flow, clamped_basis

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)


def os_operators_dense(n, alpha, Re):
    N, h, y = grid(n)
    D2 = d2_dirichlet(N, h).toarray()
    D4 = d4_clamped(N, h).toarray()
    U, Up, Upp = base_flow("poiseuille", y)
    I = np.eye(N)
    B = D2 - alpha ** 2 * I
    A = -1j * alpha * U[:, None] * B + 1j * alpha * np.diag(Upp) + (D4 - 2 * alpha ** 2 * D2 + alpha ** 4 * I) / Re
    return A, B, h


def energy_generator(A, B):
    L = la.solve(B, A)
    F = la.cholesky(-B)                      # upper: F^T F = -B
    return F @ L @ la.inv(F)


def spectral_generator(n, alpha, Re, K):
    A, B, h = os_operators_dense(n, alpha, Re)
    N = A.shape[0]
    _, V = clamped_basis(N, h)
    Vk = V[:, :K]
    Ak, Bk = Vk.T @ A @ Vk, Vk.T @ B @ Vk
    return energy_generator(Ak, Bk)


def gain(Lt, w):
    z = -1j * w
    s = la.svdvals(z * np.eye(len(Lt)) - Lt)
    return 1 / s[-1], s


if __name__ == "__main__":
    alpha, Re, nref = 1.0, 2000.0, 9
    ws = np.linspace(0.05, 1.0, 39)
    A, B, h = os_operators_dense(nref, alpha, Re)
    Lfull = energy_generator(A, B)
    Gref = np.array([gain(Lfull, w)[0] for w in ws])
    log("reference peak", ws[np.argmax(Gref)], Gref.max())
    R = {"alpha": alpha, "Re": Re, "nref": nref, "w": ws.tolist(), "G_ref": Gref.tolist(), "spectral": {}}
    for K in [8, 16, 32, 64]:
        Lt = spectral_generator(nref, alpha, Re, K)
        G, gaps, lmax = [], [], []
        for w in ws:
            g, s = gain(Lt, w)
            lam = np.sort(s ** 2)
            G.append(g); gaps.append((lam[1] - lam[0]) / lam[-1]); lmax.append(lam[-1])
        G = np.array(G)
        R["spectral"][K] = {"G": G.tolist(), "rel_gap_bottom": gaps, "lambda_max": lmax,
                            "max_rel_err": float(np.max(np.abs(G - Gref) / Gref)),
                            "peak_w": float(ws[np.argmax(G)]), "peak_G": float(G.max())}
        log("K", K, "max rel err", f"{R['spectral'][K]['max_rel_err']:.2e}", "peak", ws[np.argmax(G)], G.max(),
            "min rel gap", f"{min(gaps):.1e}", "lambda_max", f"{max(lmax):.2e}")
    # full-grid conditioning for comparison
    gaps_full = []
    for w in ws[::6]:
        s = gain(Lfull, w)[1]; lam = np.sort(s ** 2)
        gaps_full.append((lam[1] - lam[0]) / lam[-1])
    R["full_grid_rel_gap"] = gaps_full
    log("full grid min rel gap", f"{min(gaps_full):.1e}")
    json.dump(R, open("results_resolvent_classical.json", "w"), indent=1, default=float)
