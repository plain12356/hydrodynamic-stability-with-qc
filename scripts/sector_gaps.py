"""Relative bottom gaps of H(z) within each parity sector: 32-mode register vs full grid (Re=2000, alpha=1)."""
import json, numpy as np, scipy.linalg as la
from resolvent import spectral_generator, os_operators_dense, energy_generator
A, B, h = os_operators_dense(9, 1.0, 2000.0); Lf = energy_generator(A, B); N = Lf.shape[0]
F = la.cholesky(-np.asarray(B.todense() if hasattr(B, "todense") else B))      # -B = F^T F (upper)
Rm = np.fliplr(np.eye(N)); Pt = F @ Rm @ la.inv(F)
print("grid: ||[Lf,Pt]||/||Lf|| =", np.linalg.norm(Lf @ Pt - Pt @ Lf) / np.linalg.norm(Lf), " ||Pt^T Pt - I|| =", np.linalg.norm(Pt.T @ Pt - np.eye(N)))
Lt = spectral_generator(9, 1.0, 2000.0, 32); K = 32
def sector_gap_spec(w):
    Z = -1j * w * np.eye(K) - Lt; H = Z.conj().T @ Z; lmax = la.eigvalsh(H)[-1]
    out = {}
    for nm, idx in [("even", np.arange(0, K, 2)), ("odd", np.arange(1, K, 2))]:
        e = la.eigvalsh(H[np.ix_(idx, idx)]); out[nm] = (e[1] - e[0]) / lmax
    return out
def sector_gap_grid(w):
    Z = -1j * w * np.eye(N) - Lf; H = Z.conj().T @ Z; e, V = la.eigh(H)
    par = np.real(np.einsum("ij,ij->j", V.conj(), Pt @ V))
    out = {}
    for nm, sgn in [("even", 1), ("odd", -1)]:
        es = e[np.sign(par) == sgn][:2]; out[nm] = (es[1] - es[0]) / e[-1]
    return out, float(np.max(np.abs(np.abs(par[:6]) - 1)))
ws = [round(0.05 + 0.025 * k, 3) for k in range(39)]
rows = []
for w in ws:
    gs = sector_gap_spec(w); gg, perr = sector_gap_grid(w)
    rows.append({"w": w, "spec_even": gs["even"], "spec_odd": gs["odd"], "grid_even": gg["even"], "grid_odd": gg["odd"], "parity_purity_err": perr})
spec_min = min(min(r["spec_even"], r["spec_odd"]) for r in rows); grid_min = min(min(r["grid_even"], r["grid_odd"]) for r in rows)
ratio = [min(r["spec_even"], r["spec_odd"]) / min(r["grid_even"], r["grid_odd"]) for r in rows]
print("min in-sector gap: 32 modes %.2e, full grid %.2e; ratio per w: min %.1e max %.1e" % (spec_min, grid_min, min(ratio), max(ratio)))
print("max parity-purity error on grid:", max(r["parity_purity_err"] for r in rows))
for r in rows[::4]: print(r["w"], "%.1e %.1e | grid %.1e %.1e" % (r["spec_even"], r["spec_odd"], r["grid_even"], r["grid_odd"]))
json.dump({"rows": rows, "spec_min": spec_min, "grid_min": grid_min}, open("m5/results_sector_gaps.json", "w"), indent=1, default=float)
