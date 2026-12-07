"""Relative bottom gap of H(z) = (z-L~)^H (z-L~) at the critical Orr-Sommerfeld eigenvalue, within the parity sector of
the critical mode, for the spectral register (K clamped modes) on grids n=6..10. Compares with m5/results_cond_sectors.json
(grid encoding). Writes results_gap_spectral.json. Run from code/m8."""
import sys, json, numpy as np, scipy.linalg as la
sys.path.insert(0, "..")
from resolvent import spectral_generator
R1 = json.load(open("../results.json"))
out = []
for row in R1["os"]["rows"]:
    n = row["n"]
    if n > 10: break
    rec = {"n": n, "N": 2 ** n}
    for K in [16, 32]:
        if K > 2 ** n - 1: continue
        Lt = spectral_generator(n, row["alpha"], row["Rec"], K)
        ev = la.eigvals(Lt); z = ev[np.argmax(ev.real)]
        Z = z * np.eye(K) - Lt; H = Z.conj().T @ Z; lmax = la.eigvalsh(H)[-1]
        sec = {nm: la.eigvalsh(H[np.ix_(idx, idx)]) for nm, idx in [("even", np.arange(0, K, 2)), ("odd", np.arange(1, K, 2))]}
        crit = min(sec, key=lambda k: sec[k][0])
        rec[f"K{K}"] = {"sector": crit, "gap_in_sector": (sec[crit][1] - sec[crit][0]) / lmax, "lam0_over_max": sec[crit][0] / lmax}
    out.append(rec); print(rec, flush=True)
json.dump(out, open("results_gap_spectral.json", "w"), indent=1, default=float)
