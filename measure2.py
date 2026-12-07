"""Measurement sub-milestone: where the N^3 shot growth comes from, and what removes it.

For the energy-stability ground state at Re_E (plane Couette / Poiseuille, alpha = 0) compute
  * spectral decay of u and v in the sine basis and in the clamped-biharmonic eigenbasis
  * per-shot sigma for several measurement schemes
      S-sine   : strain (pos/X) + sine/Z + boundary (pos/Z)            [Milestone 1 scheme]
      S-clamp3 : strain + sine/Z (u visc, v Laplacian part) + clamped eigenbasis for D4c
      S-clamp2 : strain + controlled transform (u -> DST, v -> eigenbasis of full v-viscous op)
  * cost to reach eps = 1% of <dissipation>:
      sampling            shots   = (sum sigma)^2 / eps^2
      quantum mean est.   queries ~ (sum sigma) / eps          (Montanaro 2015, up to logs)
      block-encoding QAE  queries ~ alpha / eps, alpha = Pauli 1-norm of A (n <= 10)
  * MPO (operator-Schmidt) bond dimension of the basis transforms, with/without output bit reversal
Writes results_measure.json.
"""
import json, time
import numpy as np
from qstab import *

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
S1 = json.load(open("summary.json"))
BETA = {"couette": S1["beta_couette"], "poiseuille": S1["beta_poiseuille"]}


def clamped_basis(N, h, extra=None):
    """Orthonormal eigenvectors (columns) of D4c (+ extra), ascending, sign fixed so that the
    first entry is positive (like the sine basis)."""
    M = d4_clamped(N, h).toarray()
    if extra is not None:
        M = M + extra
    w, V = np.linalg.eigh(M)
    V = V * np.sign(V[0, :] + 1e-300)
    return w, V


def strain_setting(Up, u, v):
    pp, pm = np.abs(u + v) ** 2 / 2, np.abs(u - v) ** 2 / 2
    vals, probs = np.concatenate([Up / 2, -Up / 2]), np.concatenate([pp, pm])
    m = probs @ vals
    return m, np.sqrt(max(probs @ vals ** 2 - m ** 2, 0))


def diag_setting(probs, vals):
    m = probs @ vals
    return m, np.sqrt(max(probs @ vals ** 2 - m ** 2, 0))


def schemes(n, flow, beta, Re, x):
    N, h, y = grid(n)
    _, Up, _ = base_flow(flow, y)
    u, v = x[:N], x[N:]
    S = dst1_matrix(N)
    k = np.arange(1, N + 1)
    lam = (4.0 / h ** 2) * np.sin(k * np.pi / (2 * (N + 1))) ** 2
    uh, vh = S @ u, S @ v
    out = {}
    st = strain_setting(Up, u, v)
    # Milestone-1 scheme (sine + boundary)
    ad = adapted_settings_energy(n, flow, beta, Re, x)
    out["sine"] = {k_: ad[k_] for k_ in ad}
    # clamped, 3 settings
    mu, Vc = clamped_basis(N, h)
    vc = Vc.T @ v
    sine_part = diag_setting(np.concatenate([np.abs(uh) ** 2, np.abs(vh) ** 2]),
                             np.concatenate([(beta ** 2 + lam) / Re, (2 * beta ** 2 * lam + beta ** 4) / (Re * beta ** 2)]))
    clamp_part = diag_setting(np.abs(vc) ** 2, mu / (Re * beta ** 2))
    out["clamp3"] = {"strain": st, "sine": sine_part, "clamped": clamp_part}
    # clamped, 2 settings: v measured in eigenbasis of its full viscous operator
    L = -d2_dirichlet(N, h).toarray()
    w2, V2 = clamped_basis(N, h, extra=2 * beta ** 2 * L + beta ** 4 * np.eye(N))
    v2 = V2.T @ v
    ctrl = diag_setting(np.concatenate([np.abs(uh) ** 2, np.abs(v2) ** 2]),
                        np.concatenate([(beta ** 2 + lam) / Re, w2 / (Re * beta ** 2)]))
    out["clamp2"] = {"strain": st, "controlled": ctrl}
    spectra = {"k": k, "uh2": np.abs(uh) ** 2, "vh2": np.abs(vh) ** 2, "vc2": np.abs(vc) ** 2}
    return out, spectra


def op_schmidt_rank(U, tol):
    """Max operator-Schmidt rank over qubit cuts (interleaved row/col bits), discarded weight
    <= tol relative to ||U||_F^2."""
    N = U.shape[0]
    n = int(round(np.log2(N)))
    T = U.reshape((2,) * (2 * n))
    perm = [ax for q in range(n) for ax in (q, n + q)]
    T = T.transpose(perm)
    tot = np.sum(np.abs(U) ** 2)
    ranks = []
    for c in range(1, n):
        s = np.linalg.svd(T.reshape(4 ** c, 4 ** (n - c)), compute_uv=False)
        w = np.cumsum((s ** 2)[::-1])[::-1] / tot
        ranks.append(max(int(np.searchsorted(-w, -tol)), 1))
    return max(ranks)


def bitrev_perm(n):
    return np.array([int(format(i, f"0{n}b")[::-1], 2) for i in range(2 ** n)])


R = {"schemes": {}, "spectra": {}, "mpo": []}
for flow in ["couette", "poiseuille"]:
    beta = BETA[flow]
    rows = []
    for n in range(3, 13):
        ReE, xv = energy_ReE_beta(n, flow, beta, return_vec=True)
        N = 2 ** n
        x = xv.copy(); x[N:] *= -1; x /= np.linalg.norm(x)
        Dmat, Pm = energy_operators(n, flow, beta)
        diss = float(x @ (Dmat @ x)) / ReE
        eps = 0.01 * diss
        sc, spec = schemes(n, flow, beta, ReE, x)
        row = {"n": n, "N": N, "eps": eps}
        for name, sets in sc.items():
            sig = sum(s for _, s in sets.values())
            mean = sum(m for m, _ in sets.values())
            row[name] = {"sigma": sig, "mean": mean, "shots": (sig / eps) ** 2, "qme_queries": sig / eps,
                         "parts": {k_: s for k_, (m_, s) in sets.items()}}
        row["expA"] = float(x @ ((Dmat / ReE + Pm) @ x))
        if n <= 10:
            from qstab import pauli_coeffs
            cA = pauli_coeffs((Dmat / ReE + Pm).toarray()).ravel()
            alpha = float(np.sum(np.abs(cA[1:])))
            row["pauli_1norm"] = alpha
            row["qae_queries"] = alpha / eps
        rows.append(row)
        log(flow, n, {k_: (f"{row[k_]['sigma']:.3g}" if isinstance(row[k_], dict) else row[k_]) for k_ in ["sine", "clamp3", "clamp2"]},
            "mean-check", f"{row['clamp3']['mean']:.2e} vs {row['expA']:.2e}", "alpha", row.get("pauli_1norm"))
        if n == 10:
            R["spectra"][flow] = {k_: v_.tolist() for k_, v_ in spec.items()}
    R["schemes"][flow] = rows

# MPO bond dimension of the transforms
for n in range(4, 12):
    N, h, y = grid(n)
    S = dst1_matrix(N)
    _, Vc = clamped_basis(N, h)
    br = bitrev_perm(n)
    row = {"n": n}
    for name, U in [("dst", S), ("clamped", Vc.T)]:
        for tol in [1e-6, 1e-10]:
            row[f"{name}_{tol:g}"] = op_schmidt_rank(U, tol)
            row[f"{name}_bitrev_{tol:g}"] = op_schmidt_rank(U[br, :], tol)
    # the change of basis between the two (how far the clamped basis is from the sine basis)
    W = Vc.T @ S.T
    row["clamped_from_sine_1e-06"] = op_schmidt_rank(W, 1e-6)
    R["mpo"].append(row)
    log("mpo", row)

json.dump(R, open("results_measure.json", "w"), indent=1, default=float)
log("done")
