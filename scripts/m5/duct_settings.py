"""2D duct measurement without position-controlled rotations: production split into two settings,
P_uv (component pair u,v in the X basis) and P_uw (pair u,w), each with position-independent component gates.
Compares the shot count with the earlier position-controlled-rotation setting."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
from duct2d import Duct
from qstab import dst1_matrix

def sine2(d):
    Sy, Sz = dst1_matrix(d.Ny), dst1_matrix(d.Nz)
    ky, kz = np.arange(1, d.Ny + 1), np.arange(1, d.Nz + 1)
    ly = (4 / d.hy ** 2) * np.sin(ky * np.pi / (2 * (d.Ny + 1))) ** 2
    lz = (4 / d.hz ** 2) * np.sin(kz * np.pi / (2 * (d.Nz + 1))) ** 2
    return np.kron(Sy, Sz), (ly[:, None] + lz[None, :]).ravel()

rows = []
for n in [4, 5, 6, 7]:
    d = Duct(n, n, 1.0)
    ReE, x = d.ReE(2, return_vec=True, sigma_guess=1 / 45)
    NN = d.Ny * d.Nz
    u, psi = x[:NN], x[NN:]
    vw = d.G @ psi; v, w = vw[:NN], vw[NN:]
    nrm = np.sqrt(u @ u + v @ v + w @ w); u, v, w = u / nrm, v / nrm, w / nrm
    if np.sum(u * (d.Uy * v + d.Uz * w)) < 0: u = -u
    S2, lam = sine2(d)
    pD = np.concatenate([(S2 @ u) ** 2, (S2 @ v) ** 2, (S2 @ w) ** 2]); vD = np.concatenate([lam] * 3)
    Dm = pD @ vD; Ds = np.sqrt(pD @ vD ** 2 - Dm ** 2)
    # P_uv: outcome +-U_y/2 on the (u,v) pair, 0 on w
    Puv = np.sum(d.Uy * u * v); Suv = np.sqrt(np.sum(d.Uy ** 2 / 4 * (u ** 2 + v ** 2)) - Puv ** 2)
    Puw = np.sum(d.Uz * u * w); Suw = np.sqrt(np.sum(d.Uz ** 2 / 4 * (u ** 2 + w ** 2)) - Puw ** 2)
    P = Puv + Puw
    shots_split = ((Ds / Dm + (Suv + Suw) / P) / 0.01) ** 2
    # earlier: one setting with a position-controlled rotation
    g = np.sqrt(d.Uy ** 2 + d.Uz ** 2) + 1e-300; s = (d.Uy * v + d.Uz * w) / g
    pp, pm = (u + s) ** 2 / 2, (-u + s) ** 2 / 2
    vals = np.concatenate([g / 2, -g / 2]); probs = np.concatenate([pp, pm])
    Pm_ = probs @ vals; Ps = np.sqrt(probs @ vals ** 2 - Pm_ ** 2)
    shots_rot = ((Ds / Dm + Ps / Pm_) / 0.01) ** 2
    rows.append({"n": n, "N": d.Ny, "ReE": ReE, "D": Dm, "sigma_D": Ds, "P": P, "sigma_uv": Suv, "sigma_uw": Suw,
                 "shots_split": shots_split, "shots_rotation": shots_rot, "ratio_check": Dm / P})
    print(rows[-1])
json.dump(rows, open("./m5/results_duct_settings.json", "w"), indent=1, default=float)
