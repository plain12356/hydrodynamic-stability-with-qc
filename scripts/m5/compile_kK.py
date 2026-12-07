"""Compile Q (see compile_correction.py) with staircases of k-qubit real gates on a line [c, q_{n-1}, ..., q_0]."""
import sys, json, time
sys.path.insert(0, "./m5")
import numpy as np, scipy.linalg as la
from compile_correction import target as _target

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

class StairK:
    def __init__(self, nq, k, n_stairs, rng):
        self.nq, self.k = nq, k
        self.sites = []
        for s in range(n_stairs):
            seq = list(range(nq - k + 1))
            if s % 2: seq = seq[::-1]
            self.sites += [tuple(range(p, p + k)) for p in seq]
        d = 2 ** k
        self.G = [la.expm(0.02 * (lambda A: A - A.T)(rng.normal(size=(d, d)))) for _ in self.sites]

    def apply(self, T, g, transpose=False):
        k, s = self.k, self.sites[g]
        Gm = (self.G[g].T if transpose else self.G[g]).reshape((2,) * (2 * k))
        T = np.tensordot(Gm, T, axes=(list(range(k, 2 * k)), list(s)))
        return np.moveaxis(T, list(range(k)), list(s))

def compile_k(Q, n, r, k, n_stairs, KK=None, sweeps=2000, seed=0, tol=1e-12, init=None):
    rng = np.random.default_rng(seed)
    nq = n + 1
    C = StairK(nq, k, n_stairs, rng)
    if init is not None:
        C.G[:len(init)] = [g.copy() for g in init]
    K2 = Q.shape[1]; M = 2 ** n; K = K2 // 2
    Vin = np.zeros((2 ** nq, K2))
    for m in range(K):
        Vin[m, m] = 1; Vin[M + m, K + m] = 1
    shape = (2,) * nq + (K2,)
    A0, B0 = Vin.reshape(shape), Q.reshape(shape)
    hist = []
    for sw in range(sweeps):
        Bs = [None] * len(C.G); B = B0
        for g in reversed(range(len(C.G))):
            Bs[g] = B; B = C.apply(B, g, transpose=True)
        A = A0
        for g in range(len(C.G)):
            s = C.sites[g]
            axes = [ax for ax in range(nq + 1) if ax not in s]
            E = np.tensordot(Bs[g], A, axes=(axes, axes)).reshape(2 ** k, 2 ** k)
            Uu, _, Vt = np.linalg.svd(E)
            C.G[g] = Uu @ Vt
            A = C.apply(A, g)
        F = np.sum(A * B0) / K2
        hist.append(1 - F)
        if hist[-1] < tol or (sw > 100 and hist[-100] - hist[-1] < 1e-3 * hist[-1]):
            break
    Uv = A.reshape(2 ** nq, K2)
    colerr = np.sqrt(np.sum((Uv - Q) ** 2, axis=0)).max()
    return C, hist[-1], colerr, sw + 1

if __name__ == "__main__":
    k = int(sys.argv[1]); r = int(sys.argv[2]); ns = [int(a) for a in sys.argv[3].split(",")]; KK = int(sys.argv[4])
    out = []
    for n in ns:
        Qf = _target(n, r); Kf = 2 ** r; M = 2 ** n
        cols = list(range(KK)) + list(range(Kf, Kf + KK)); Q = Qf[:, cols]
        prev = None
        for stairs in range(1, 9):
            C, inf, ce, nsw = compile_k(Q, n, r, k, stairs, seed=stairs, sweeps=4000, init=None if prev is None else prev.G)
            prev = C
            log(f"k={k} r={r} n={n} stairs={stairs} gates={len(C.G)} infid={inf:.2e} colerr={ce:.2e} sweeps={nsw}")
            out.append({"k": k, "r": r, "n": n, "stairs": stairs, "gates": len(C.G), "infidelity": inf, "max_col_err": ce, "sweeps": nsw})
            if ce < 1e-3: break
        json.dump(out, open(f"./m5/results_compile_k{k}_r{r}_K{KK}.json", "w"), indent=1, default=float)
    json.dump(out, open(f"./m5/results_compile_k{k}_r{r}_K{KK}.json", "w"), indent=1, default=float)
