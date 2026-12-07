"""Milestone 1 driver: benchmarks, measurement cost, MPS ranks, conditioning of H(z).
Writes results.json. Run:  python3 run_m1.py"""
import json, time
import numpy as np
import scipy.linalg as la
from qstab import *

R = {"energy": {}, "os": {}, "measure": {}, "qtt": {}, "conditioning": {}}
T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- 1. energy stability
for flow in ["couette", "poiseuille"]:
    rows = []
    for n in range(3, 12):
        Re, b = energy_ReE(n, flow)
        rows.append({"n": n, "N": 2 ** n, "ReE": Re, "beta": b})
        log(flow, n, Re, b)
    # Richardson (second order in h, h ~ 1/(N+1))
    a, c = rows[-2], rows[-1]
    ha, hc = 2 / (a["N"] + 1), 2 / (c["N"] + 1)
    ext = (c["ReE"] * ha ** 2 - a["ReE"] * hc ** 2) / (ha ** 2 - hc ** 2)
    R["energy"][flow] = {"rows": rows, "richardson": ext}
    log(flow, "Richardson", ext)

# ---------------------------------------------------------------- 2. Orr-Sommerfeld
rows = []
for n in range(6, 14):
    Re, a = os_Rec(n)
    c = os_least_stable(n, a, Re)
    rows.append({"n": n, "N": 2 ** n, "Rec": Re, "alpha": a, "cr": c.real, "ci": c.imag})
    log("OS", n, Re, a, c)
a, c = rows[-2], rows[-1]
ha, hc = 2 / (a["N"] + 1), 2 / (c["N"] + 1)
R["os"] = {"rows": rows,
           "richardson": (c["Rec"] * ha ** 2 - a["Rec"] * hc ** 2) / (ha ** 2 - hc ** 2)}
log("OS Richardson", R["os"]["richardson"])

# ---------------------------------------------------------------- 3. measurement cost (energy problem)
for flow in ["couette", "poiseuille"]:
    beta = R["energy"][flow]["rows"][-1]["beta"]       # converged beta*
    rows = []
    for n in range(3, 15):
        ReE, x = energy_ReE_beta(n, flow, beta, return_vec=True)
        N = 2 ** n
        x = x.copy(); x[N:] *= -1; x /= np.linalg.norm(x)
        Dmat, Pm = energy_operators(n, flow, beta)
        A = Dmat / ReE + Pm
        expA = float(x @ (A @ x))
        diss = float(x @ (Dmat @ x)) / ReE
        eps = 0.01 * diss
        ad = adapted_settings_energy(n, flow, beta, ReE, x)
        sig_ad = sum(s for _, s in ad.values())
        mean_ad = sum(m for m, _ in ad.values())
        row = {"n": n, "N": N, "ReE": ReE, "expA": expA, "dissipation": diss,
               "adapted_mean_check": mean_ad,
               "sigma_adapted": sig_ad, "shots_adapted": (sig_ad / eps) ** 2,
               "sigma_strain": ad["strain"][1], "sigma_boundary": ad["boundary"][1],
               "sigma_viscous": ad["viscous"][1]}
        if n <= 10:
            sig_nv, nterms = naive_shot_sigma(A.toarray(), x)
            row.update({"sigma_naive": sig_nv, "shots_naive": (sig_nv / eps) ** 2,
                        "pauli_terms": nterms})
        rows.append(row)
        log("measure", flow, n, {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items()})
    R["measure"][flow] = {"beta": beta, "eps_rule": "1% of <dissipation>", "rows": rows}

# ---------------------------------------------------------------- 4. MPS / QTT ranks
for flow in ["couette", "poiseuille"]:
    beta = R["energy"][flow]["rows"][-1]["beta"]
    rows = []
    for n in range(4, 15):
        _, x = energy_ReE_beta(n, flow, beta, return_vec=True)
        r6 = schmidt_ranks(x, 1e-6)
        r10 = schmidt_ranks(x, 1e-10)
        rows.append({"n": n, "chi_1e-6": max(r6), "chi_1e-10": max(r10), "ranks_1e-6": r6})
        log("qtt energy", flow, n, max(r6), max(r10))
    R["qtt"]["energy_" + flow] = rows
rows = []
for row in R["os"]["rows"]:
    n = row["n"]
    c, v = os_least_stable(n, row["alpha"], row["Rec"], return_vec=True)
    r6 = schmidt_ranks(v, 1e-6); r10 = schmidt_ranks(v, 1e-10)
    rows.append({"n": n, "chi_1e-6": max(r6), "chi_1e-10": max(r10)})
    log("qtt OS", n, max(r6), max(r10))
R["qtt"]["os_critical"] = rows
# OS least-stable mode at higher Re (thinner critical/wall layers), fixed grid n = 12
rows = []
for Re in [5772.22, 1e4, 3e4, 1e5]:
    c, v = os_least_stable(12, 1.0, Re, sigma=0.2 + 0j, k=10, return_vec=True)
    rows.append({"Re": Re, "c": [c.real, c.imag], "chi_1e-6": max(schmidt_ranks(v, 1e-6)),
                 "chi_1e-10": max(schmidt_ranks(v, 1e-10))})
    log("qtt OS vs Re", rows[-1])
R["qtt"]["os_vs_Re_n12_alpha1"] = rows

# ---------------------------------------------------------------- 5. conditioning of H(z) at the critical eigenvalue
rows = []
for row in R["os"]["rows"]:
    n = row["n"]
    if n > 10:
        break
    A, B = os_operators(n, row["alpha"], row["Rec"])
    A, B = A.toarray(), B.toarray()
    c = os_least_stable(n, row["alpha"], row["Rec"])
    K = A - c * B
    ev_raw = la.eigvalsh(K.conj().T @ K)
    Lop = np.linalg.solve(B, A)                 # preconditioned operator L = B^-1 A
    Kp = Lop - c * np.eye(len(Lop))
    ev_pre = la.eigvalsh(Kp.conj().T @ Kp)
    rows.append({"n": n,
                 "raw_lam0_over_max": ev_raw[0] / ev_raw[-1], "raw_gap_rel": (ev_raw[1] - ev_raw[0]) / ev_raw[-1],
                 "pre_lam0_over_max": ev_pre[0] / ev_pre[-1], "pre_gap_rel": (ev_pre[1] - ev_pre[0]) / ev_pre[-1]})
    log("cond", rows[-1])
R["conditioning"]["H_z_at_critical_mode"] = rows

json.dump(R, open("results.json", "w"), indent=1, default=float)
log("done")
