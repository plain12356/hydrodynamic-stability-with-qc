"""Bottom gap of H(z) at the critical Orr-Sommerfeld eigenvalue on the grid, within the parity sector of the
critical mode (centreline reflection), with and without preconditioning. Compares with the all-sector gap of
results.json. Writes m5/results_cond_sectors.json."""
import json, numpy as np, scipy.linalg as la
from qstab import os_operators, os_least_stable
R1 = json.load(open("results.json"))
rows = []
for row in R1["os"]["rows"]:
    n = row["n"]
    if n > 10: break
    A, B = os_operators(n, row["alpha"], row["Rec"]); A, B = A.toarray(), B.toarray(); N = len(A)
    c = os_least_stable(n, row["alpha"], row["Rec"])
    Rm = np.fliplr(np.eye(N))
    comm = max(np.linalg.norm(A @ Rm - Rm @ A) / np.linalg.norm(A), np.linalg.norm(B @ Rm - Rm @ B) / np.linalg.norm(B))
    half = N // 2
    E = np.zeros((N, half)); O = np.zeros((N, half))
    for j in range(half):
        E[j, j] = E[N - 1 - j, j] = 1 / np.sqrt(2); O[j, j] = 1 / np.sqrt(2); O[N - 1 - j, j] = -1 / np.sqrt(2)
    out = {"n": n, "N": N, "reflection_commutator": comm}
    for tag, K in [("raw", A - c * B), ("pre", np.linalg.solve(B, A) - c * np.eye(N))]:
        H = K.conj().T @ K; lmax = la.eigvalsh(H)[-1]
        sec = {}
        for nm, Q in [("even", E), ("odd", O)]:
            e = la.eigvalsh(Q.T @ H @ Q); sec[nm] = e
        crit = min(sec, key=lambda k: sec[k][0])          # sector holding the critical mode
        other = "odd" if crit == "even" else "even"
        out[tag] = {"critical_sector": crit, "gap_in_sector": (sec[crit][1] - sec[crit][0]) / lmax,
                    "gap_all": (min(sec[crit][1], sec[other][0]) - sec[crit][0]) / lmax,
                    "lam0_over_max": sec[crit][0] / lmax}
    rows.append(out)
    print(n, N, f"comm={comm:.1e}", {t: (out[t]["critical_sector"], f"in={out[t]['gap_in_sector']:.2e}", f"all={out[t]['gap_all']:.2e}") for t in ["raw", "pre"]}, flush=True)
def slope(key, sub, ns):
    xs = [np.log(r["N"]) for r in rows if r["n"] in ns]; ys = [np.log(r[key][sub]) for r in rows if r["n"] in ns]
    return np.polyfit(xs, ys, 1)[0]
res = {"rows": rows}
for key in ["raw", "pre"]:
    for sub in ["gap_in_sector", "gap_all"]:
        ns = [6, 7, 8, 9] if key == "raw" else [6, 7, 8, 9, 10]
        res[f"slope_{key}_{sub}"] = slope(key, sub, ns); print(key, sub, "slope", round(res[f"slope_{key}_{sub}"], 2))
json.dump(res, open("m5/results_cond_sectors.json", "w"), indent=1, default=float)
