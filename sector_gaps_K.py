"""In-sector relative bottom gaps of H(z) over w in [0.05, 1] for K = 8, 16, 32, 64 clamped modes and the full grid
(Re=2000, alpha=1). Also the sector gains G_even, G_odd of the 32-mode problem. Writes m5/results_sector_gaps_K.json."""
import json, numpy as np, scipy.linalg as la
from resolvent import spectral_generator, os_operators_dense, energy_generator
A, B, h = os_operators_dense(9, 1.0, 2000.0); Lf = energy_generator(A, B); N = Lf.shape[0]
F = la.cholesky(-np.asarray(B)); Pt = F @ np.fliplr(np.eye(N)) @ la.inv(F)
ws = [round(0.05 + 0.025 * k, 3) for k in range(39)]
def spec(K):
    Lt = spectral_generator(9, 1.0, 2000.0, K)
    gmin, Ge, Go = [], [], []
    for w in ws:
        Z = -1j * w * np.eye(K) - Lt; H = Z.conj().T @ Z; lmax = la.eigvalsh(H)[-1]
        g = []
        for idx, store in [(np.arange(0, K, 2), Ge), (np.arange(1, K, 2), Go)]:
            e = la.eigvalsh(H[np.ix_(idx, idx)]); g.append((e[1] - e[0]) / lmax); store.append(1 / np.sqrt(e[0]))
        gmin.append(min(g))
    return gmin, Ge, Go
out = {"w": ws, "K": {}}
for K in [8, 16, 32, 64]:
    gmin, Ge, Go = spec(K)
    out["K"][str(K)] = {"min_gap_per_w": gmin, "min_gap": min(gmin), "G_even": Ge, "G_odd": Go}
    print(K, "min in-sector gap %.2e" % min(gmin), flush=True)
gg = []
for w in ws:
    Z = -1j * w * np.eye(N) - Lf; H = Z.conj().T @ Z; e, V = la.eigh(H)
    par = np.sign(np.real(np.einsum("ij,ij->j", V.conj(), Pt @ V)))
    g = [(e[par == s][1] - e[par == s][0]) / e[-1] for s in (1, -1)]; gg.append(min(g))
out["grid_min_gap_per_w"] = gg; out["grid_min_gap"] = min(gg)
r32 = [a / b for a, b in zip(out["K"]["32"]["min_gap_per_w"], gg)]; r64 = [a / b for a, b in zip(out["K"]["64"]["min_gap_per_w"], gg)]
out["ratio32"] = [min(r32), max(r32)]; out["ratio64"] = [min(r64), max(r64)]
print("grid min %.2e; ratio32 %.1e-%.1e; ratio64 %.1e-%.1e" % (min(gg), min(r32), max(r32), min(r64), max(r64)))
json.dump(out, open("m5/results_sector_gaps_K.json", "w"), indent=1, default=float)
