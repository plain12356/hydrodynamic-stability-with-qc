"""Variational compilation of the component-controlled clamped correction Q (before the DST-I).

Register: component qubit c and n position qubits (N = 2^n - 1 interior points on |1>..|2^n-1>).
Input: |c>|0^{n-r}>|m>,  m = 0..2^r-1  (mode index of the variational register).
  c=0 (u):  |m>  -> |m+1>                         (sine mode m+1)
  c=1 (v):  |m>  -> sum_k W[k, m] |k>,  W = S Phi  (sine coefficients of clamped mode m)
Circuit: staircases of real 2-qubit gates (O(4), <= 3 CNOTs each) on a line, optimised by polar sweeps.
Reports infidelity 1 - Tr(Q^T U V)/2^{r+1} and max column error vs number of gates.
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np, scipy.linalg as la
from qstab import d2_dirichlet, d4_clamped

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
BETA = 2.043710799921921      # Poiseuille optimum

def target(n, r, beta=BETA):
    M = 2 ** n; N = M - 1; h = 2.0 / M
    j = np.arange(1, M)
    S = np.sqrt(2 / M) * np.sin(np.pi * np.outer(j, j) / M)
    L = -d2_dirichlet(N, h).toarray()
    Dv = d4_clamped(N, h).toarray() + 2 * beta ** 2 * L + beta ** 4 * np.eye(N)
    w, Phi = la.eigh(Dv)
    Phi = Phi * np.sign(Phi[0, :])
    W = S @ Phi                                   # rows: sine index k=1..N, cols: clamped modes
    K = 2 ** r
    Q = np.zeros((2 * M, 2 * K))                  # output index = c*M + reg, input = c*K + m
    for m in range(K):
        Q[m + 1, m] = 1.0                         # u: m -> m+1
        Q[M + 1:, K + m] = W[:, m]                # v: clamped mode m -> sine coefficients
    return Q

class Staircase:
    """gates on bonds (i, i+1) of a line of nq qubits; qubit order on the line: [c, q_{n-1}, ..., q_0]."""
    def __init__(self, n, n_stairs, rng):
        self.nq = n + 1
        # line position p -> tensor axis: axis 0 = c (MSB of output index c*M+reg), axis 1.. = q_{n-1}..q_0
        self.bonds = []
        for s in range(n_stairs):
            seq = list(range(self.nq - 1)) if s % 2 == 0 else list(reversed(range(self.nq - 1)))
            self.bonds += [(p, p + 1) for p in seq]
        self.G = [la.expm(0.05 * (lambda A: A - A.T)(rng.normal(size=(4, 4)))) for _ in self.bonds]

    def apply(self, T, g, b, transpose=False):
        p, q = b
        Gm = (self.G[g].T if transpose else self.G[g]).reshape(2, 2, 2, 2)
        T = np.tensordot(Gm, T, axes=([2, 3], [p, q]))
        return np.moveaxis(T, [0, 1], [p, q])

def compile_Q(Q, n, r, n_stairs, sweeps=400, seed=0, tol=1e-8, init=None):
    rng = np.random.default_rng(seed)
    C = Staircase(n, n_stairs, rng)
    if init is not None:
        C.G[:len(init)] = [g.copy() for g in init]
    nq = n + 1; K2 = Q.shape[1]
    Vin = np.zeros((2 ** nq, K2))
    M = 2 ** n; K = 2 ** r
    for m in range(K):
        Vin[m, m] = 1; Vin[M + m, K + m] = 1
    shape = (2,) * nq + (K2,)
    A0 = Vin.reshape(shape); B0 = Q.reshape(shape)
    hist = []
    for sw in range(sweeps):
        # backward states B_i = G_{i+1}^T ... G_last^T Q
        Bs = [None] * len(C.G); B = B0
        for g in reversed(range(len(C.G))):
            Bs[g] = B
            B = C.apply(B, g, C.bonds[g], transpose=True)
        A = A0
        for g in range(len(C.G)):
            p, q = C.bonds[g]
            axes = [ax for ax in range(nq + 1) if ax not in (p, q)]
            E = np.tensordot(Bs[g], A, axes=(axes, axes)).reshape(4, 4)   # E[out, in] = d F / d G
            Uu, s, Vt = np.linalg.svd(E)
            C.G[g] = Uu @ Vt
            A = C.apply(A, g, C.bonds[g])
        F = np.sum(A * B0) / K2
        hist.append(1 - F)
        if 1 - F < tol or (sw > 50 and hist[-50] - hist[-1] < 1e-3 * hist[-1]):
            break
    Uv = A.reshape(2 ** nq, K2)
    colerr = np.sqrt(np.sum((Uv - Q) ** 2, axis=0)).max()
    return C, 1 - F, colerr, sw + 1

if __name__ == "__main__":
    out = []
    for r in [3, 4]:
        for n in range(r + 1, 10):
            Q = target(n, r)
            best = None; prev = None
            for stairs in range(1, 40):
                init = prev.G if prev is not None else None
                C, inf, ce, nsw = compile_Q(Q, n, r, stairs, sweeps=1500 if n <= 7 else 800, init=init, seed=stairs)
                log(f"r={r} n={n} stairs={stairs} gates={len(C.G)} infid={inf:.2e} colerr={ce:.2e} sweeps={nsw}")
                out.append({"r": r, "n": n, "stairs": stairs, "gates": len(C.G), "cnot_bound": 3 * len(C.G),
                            "infidelity": inf, "max_col_err": ce})
                prev = C
                if ce < 1e-3:
                    break
            json.dump(out, open("./m5/results_compile.json", "w"), indent=1, default=float)
