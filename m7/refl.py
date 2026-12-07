"""Reflection-based (Householder) correction circuit for clamped -> sine modes.
Qubit layout for numpy simulation: index = (c, f, x) with x the n-bit register (site 1 = MSB)."""
import numpy as np
from cauchy import columns, BETA

def mps_circuit(psi, chi_max):
    """Right-to-left sequential preparation of psi (2^L amplitudes, site 1 = MSB) with bond <= chi_max.
    Returns list of (first_site, nsites, U) acting on consecutive sites; |0..0> -> approx psi."""
    L = int(round(np.log2(len(psi)))); m = int(np.ceil(np.log2(chi_max)))
    # right-canonical MPS via SVD sweeps from the right, truncated
    T = psi.reshape([2]*L)
    Bs = [None]*L; R = psi.reshape(-1, 1).T  # (1, 2^L)
    rest = psi.reshape(1, -1); chi_r = 1
    mats = []
    M = psi.reshape(2**(L-1), 2)  # left part x last site
    # do left-to-right truncated SVD to get left part, then convert: simpler: right-to-left
    cur = psi.reshape(-1, 1)  # (2^L, 1)  rows: sites 1..L, col: right bond
    for i in range(L, 0, -1):          # site i (1-based)
        cur = cur.reshape(2**(i-1), 2*chi_r)          # rows sites 1..i-1, cols (s_i, b_i)
        if i == 1:
            B = cur.reshape(1, 2, chi_r); Bs[0] = B / np.linalg.norm(B); break
        U, s, Vt = np.linalg.svd(cur, full_matrices=False)
        keep = min(chi_max, int(np.sum(s > 1e-14*s[0])))
        Bs[i-1] = Vt[:keep].reshape(keep, 2, chi_r)
        cur = U[:, :keep] * s[:keep]; chi_r = keep
    # gates: site i gate acts on sites i..i+m (capped), maps |b_{i-1}>_{sites i..i+m-1} |0>_{i+m} -> sum B[b_{i-1},s,b_i]|s>_i |b_i>_{i+1..i+m}
    gates = []
    for i in range(1, L+1):
        B = Bs[i-1]; cl, _, cr = B.shape
        span = min(m+1, L-i+1)                         # number of sites the gate touches
        dim = 2**span
        # input: bond b_{i-1} encoded in first span-1 sites (sites i..), last site of span is fresh 0 (if span==m+1)
        # for i==1 the bond is trivial (|0..>).
        V = np.zeros((dim, cl))
        for bl in range(cl):
            for s_ in range(2):
                for br in range(cr):
                    out = s_ * 2**(span-1) + br        # site i is MSB of span, bond b_i in remaining span-1 sites
                    V[out, bl] += B[bl, s_, br]
        # input basis index for bond bl: bl encoded in first span-1 sites, last site 0 -> index bl*2 if span==m+1 else bl
        cols = [bl*2 if (span == m+1 and i+m <= L) else bl for bl in range(cl)]
        # complete isometry to unitary
        Q = np.zeros((dim, dim)); Q[:, cols] = V
        others = [c for c in range(dim) if c not in cols]
        Z, _ = np.linalg.qr(np.hstack([V, np.random.default_rng(i).normal(size=(dim, len(others)))]))
        comp = Z[:, cl:]
        comp -= V @ (V.T @ comp); comp, _ = np.linalg.qr(comp)
        Q[:, others] = comp[:, :len(others)]
        gates.append((i, span, Q))
    return gates

def apply_gate(state, L, first, span, U):
    """state shape (..., 2^L) with site 1 = MSB; apply U on sites first..first+span-1."""
    sh = state.shape[:-1]
    T = state.reshape(sh + (2**(first-1), 2**span, 2**(L-first-span+1)))
    T = np.einsum('ab,...xby->...xay', U, T)
    return T.reshape(sh + (2**L,))

def prep_state(gates, L):
    v = np.zeros(2**L); v[0] = 1
    for (i, span, U) in gates: v = apply_gate(v, L, i, span, U)
    return v

def build(n, K, chi_max, beta=BETA):
    mu, W = columns(n, K, beta)
    M = 2**n
    L = n + 1                                           # sites: flag (site 1) + register (n sites)
    preps = []; perr = []
    for j in range(K):
        w = np.zeros(M); w[1:] = W[:, j]
        u = np.zeros(2**L); u[M + j] = 1/np.sqrt(2); u[:M] = -w/np.sqrt(2)   # (|1,j> - |0,w_j>)/sqrt2
        g = mps_circuit(u, chi_max); p = prep_state(g, L)
        p *= np.sign(p @ u); perr.append(np.linalg.norm(p - u)); preps.append(g)
    return W, preps, perr

def run(n, K, chi_max):
    W, preps, perr = build(n, K, chi_max)
    M = 2**n; L = n + 1
    # simulate on the c=1 subspace only (reflections are controlled on c=1): state over (f, x)
    X = np.zeros((K, 2**L))
    for j in range(K): X[j, M + j] = 1.0              # inputs after CNOT c->f: |f=1, j>
    for g in preps:
        # R = P (I - 2|0><0|) P^T
        Y = X.copy()
        for (i, span, U) in reversed(g): Y = apply_gate(Y, L, i, span, U.T)
        Y[:, 0] *= -1
        for (i, span, U) in g: Y = apply_gate(Y, L, i, span, U)
        X = Y
    target = np.zeros((K, 2**L)); target[:, 1:M] = W[:, :K].T
    colerr = np.linalg.norm(X - target*np.sign(np.sum(X*target, axis=1, keepdims=True)), axis=1)
    return max(perr), colerr.max()

if __name__ == '__main__':
    for n in [5, 7, 9]:
        for K in [8, 16, 32]:
            if K > 2**n - 4: continue
            for chi in [4, 8]:
                pe, ce = run(n, K, chi)
                print(f"n={n} K={K} chi={chi}  max prep err {pe:.1e}  max column err {ce:.1e}", flush=True)
