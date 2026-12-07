"""Hardware-noise study, part 3: diagnostics (which setting carries the bias, true contrast) and the
global-depolarizing sensitivity Dbar/<D> against the number of modes (Proposition 4b). Appends to results."""
import sys, json
sys.path.insert(0, ".")
import numpy as np, scipy.linalg as la
R = json.load(open("./m6/results_noise.json"))
for row in R["rows"]:
    row["D_ro_rel"] = row["D_ro"] / R["D0"] - 1
    row["P_contrast_true"] = row["P_ro"] / R["P0"]
    print(f"p2={row['p2']:.0e}: D_ro bias {row['D_ro_rel']:+.3e}, true P contrast {row['P_contrast_true']:.3f}, calib f {row['contrast_f']:.3f}")
print("Dbar(K=8, n=5) =", R["Dbar"], " <D> =", R["D0"], " ratio", R["Dbar"] / R["D0"])
from qstab import grid, d2_dirichlet, clamped_basis, dst1_matrix, energy_operators
beta = 2.043710799921921; n = 10
N, h, y = grid(n)
S = dst1_matrix(N); k = np.arange(1, N + 1)
lam = (4 / h ** 2) * np.sin(k * np.pi / (2 * (N + 1))) ** 2
L = -d2_dirichlet(N, h).toarray()
w2, V2 = clamped_basis(N, h, extra=2 * beta ** 2 * L + beta ** 4 * np.eye(N))
T = la.block_diag(S.T, V2); dd = np.concatenate([beta ** 2 + lam, w2 / beta ** 2])
D, P = [m.toarray() for m in energy_operators(n, "poiseuille", beta)]
Ps = T.T @ P @ T
sens = []
for r in range(1, 7):
    Kk = 2 ** r; idx = np.concatenate([np.arange(Kk), N + np.arange(Kk)])
    Dk, Pk = dd[idx], Ps[np.ix_(idx, idx)]
    s = 1 / np.sqrt(Dk); mu, X = la.eigh(s[:, None] * (-Pk) * s[None, :])
    x = s * X[:, -1]; x /= np.linalg.norm(x)
    Dm = x @ (Dk * x)
    sens.append({"K": Kk, "qubits": r + 1, "Dbar": float(Dk.mean()), "D_opt": float(Dm), "sensitivity": float(Dk.mean() / Dm)})
    print(sens[-1])
R["sensitivity_vs_K"] = sens
json.dump(R, open("./m6/results_noise.json", "w"), indent=1)
