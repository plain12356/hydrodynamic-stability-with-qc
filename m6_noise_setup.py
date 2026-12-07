"""Hardware-noise study, part 1: problem on the circuit grid, VQE state, compiled correction, circuits.
Plane Poiseuille, energy stability, n = 5 position qubits (N = 31 interior points), K = 8 modes (r = 3).
Saves m6/setup.npz and m6/setup.json."""
import sys, json, os
sys.path.insert(0, "."); sys.path.insert(0, "./m5")
import numpy as np, scipy.linalg as la
from scipy.optimize import minimize
from qstab import d2_dirichlet, d4_clamped
from compile_correction import target
from compile_k import compile_k
os.makedirs("./m6", exist_ok=True)
BETA = 2.043710799921921
n, r = 5, 3
K, M = 2 ** r, 2 ** n
N = M - 1; h = 2.0 / M
y = -1 + h * np.arange(1, M)
Up = -2 * y
j = np.arange(1, M)
Phis = np.sqrt(2 / M) * np.sin(np.pi * np.outer(j, j) / M)
L = -d2_dirichlet(N, h).toarray()
Dv = d4_clamped(N, h).toarray() + 2 * BETA ** 2 * L + BETA ** 4 * np.eye(N)
w, Phic = la.eigh(Dv); Phic = Phic * np.sign(Phic[0, :])
lam = (4 / h ** 2) * np.sin(j * np.pi / (2 * M)) ** 2
T = la.block_diag(Phis[:, :K], Phic[:, :K])
d = np.concatenate([BETA ** 2 + lam[:K], w[:K] / BETA ** 2])
P = 0.5 * np.block([[np.zeros((N, N)), np.diag(Up)], [np.diag(Up), np.zeros((N, N))]])
PK = T.T @ P @ T
s = 1 / np.sqrt(d)
mu = la.eigvalsh(s[:, None] * (-PK) * s[None, :])
ReK = 1 / mu[-1]
print("Re_K (n=5, K=8) =", ReK, " spectrum symmetric:", mu[0], mu[-1])

# ---- VQE: RY layers + CNOT chain on 4 qubits (q0,q1,q2 = mode bits, q3 = component); index = m + 8*comp
nq = r + 1
def state(theta, L):
    psi = np.zeros(2 ** nq); psi[0] = 1
    T_ = psi.reshape((2,) * nq)                     # axes reversed: axis k <-> qubit nq-1-k
    def ry(T_, q, t):
        ax = nq - 1 - q
        c, s_ = np.cos(t / 2), np.sin(t / 2)
        a0 = np.take(T_, 0, axis=ax); a1 = np.take(T_, 1, axis=ax)
        return np.stack([c * a0 - s_ * a1, s_ * a0 + c * a1], axis=ax)
    def cx(T_, qc, qt):
        T_ = T_.copy(); axc, axt = nq - 1 - qc, nq - 1 - qt
        idx = [slice(None)] * nq; idx[axc] = 1
        sub = T_[tuple(idx)]
        axt2 = axt if axt < axc else axt - 1
        T_[tuple(idx)] = np.flip(sub, axis=axt2)
        return T_
    k = 0
    for layer in range(L + 1):
        for q in range(nq):
            T_ = ry(T_, q, theta[k]); k += 1
        if layer < L:
            for q in range(nq - 1):
                T_ = cx(T_, q, q + 1)
    return T_.reshape(-1)
def ratio(theta, L):
    c = state(theta, L)
    return (c @ (d * c)) / (-(c @ PK @ c))
best = None
Lv = 3
rng = np.random.default_rng(7)
for rs in range(12):
    th0 = rng.uniform(-np.pi, np.pi, (Lv + 1) * nq)
    res = minimize(lambda t: ratio(t, Lv) if -(state(t, Lv) @ PK @ state(t, Lv)) > 0 else 1e6, th0, method="BFGS", options={"gtol": 1e-12, "maxiter": 5000})
    if best is None or res.fun < best.fun: best = res
theta = best.x; c = state(theta, Lv)
print("VQE L=3 ratio", best.fun, "rel err", (best.fun - ReK) / ReK)

# ---- compiled correction (staircases of 3-qubit gates)
Q = target(n, r)
prev = None
for stairs in range(1, 8):
    C, inf, ce, nsw = compile_k(Q, n, r, 3, stairs, seed=stairs, sweeps=4000, init=None if prev is None else prev.G)
    prev = C
    print("stairs", stairs, "colerr", ce)
    if ce < 1e-3: break
np.savez("./m6/setup.npz", d=d, PK=PK, theta=theta, c=c, Up=Up, Phis=Phis, Phic=Phic,
         gates=np.array(C.G), sites=np.array(C.sites))
json.dump({"n": n, "r": r, "K": K, "beta": BETA, "ReK": ReK, "vqe_layers": Lv, "vqe_ratio": best.fun,
           "stairs": stairs, "colerr": ce, "b": 3}, open("./m6/setup.json", "w"), indent=1)
