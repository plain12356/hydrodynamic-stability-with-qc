"""Hardware-noise study, part 2: noisy density-matrix simulation of the dissipation and production settings.
Noise: depolarizing p1 (1q gates), p2 (CNOT); readout bit flip pm on every measured qubit.
Mitigation: (i) readout inversion; (ii) production rescaling by a calibration circuit; (iii) zero-noise
extrapolation (gate noise scaled by 1, 2, 3). Writes m6/results_noise.json."""
import sys, json
sys.path.insert(0, "./m5")
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from dst_circuit import dst1_circuit_draper

S = np.load("./m6/setup.npz"); J = json.load(open("./m6/setup.json"))
n, r, K = J["n"], J["r"], J["K"]; nq = r + 1
d, PK, theta, c, Up = S["d"], S["PK"], S["theta"], S["c"], S["Up"]
gates, sites = S["gates"], S["sites"]
Lv = J["vqe_layers"]; ReK = J["ReK"]
COMP, ANC = n, n + 1

def ansatz(qc, qubits, theta):           # qubits: [m0, m1, m2, comp]
    k = 0
    for layer in range(Lv + 1):
        for q in range(nq):
            qc.ry(theta[k], qubits[q]); k += 1
        if layer < Lv:
            for q in range(nq - 1):
                qc.cx(qubits[q], qubits[q + 1])

def calib_prep(qc, m1, m2):              # (|0>|m1> + |1>|m2>)/sqrt2 on [m0..m_{r-1}, comp]
    qc.h(COMP)
    for i in range(r):
        if (m1 >> i) & 1: qc.x(i)
        if ((m1 >> i) & 1) != ((m2 >> i) & 1): qc.cx(COMP, i)

def axis_qubit(a):
    return COMP if a == 0 else n - a

def production(prep):
    qc = QuantumCircuit(n + 2)
    prep(qc)
    for G, st in zip(gates, sites):
        qc.append(UnitaryGate(G), [axis_qubit(a) for a in reversed(st)])
    qc.compose(dst1_circuit_draper(n), qubits=list(range(n)) + [ANC], inplace=True)
    qc.h(COMP)
    return qc

def dissipation():
    qc = QuantumCircuit(nq)
    ansatz(qc, list(range(nq)), theta)
    return qc

def noise_model(p1, p2):
    nm = NoiseModel()
    if p1 > 0: nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["u", "rz", "sx", "x", "ry", "h"])
    if p2 > 0: nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    return nm

def probs(qc_t, p1, p2, measured):
    qc = qc_t.copy(); qc.save_density_matrix()
    sim = AerSimulator(method="density_matrix", noise_model=noise_model(p1, p2))
    rho = np.asarray(sim.run(qc).result().data()["density_matrix"])
    pr = np.real(np.diag(rho))
    nqq = qc_t.num_qubits
    T = pr.reshape((2,) * nqq)               # axis k <-> qubit nqq-1-k
    keep = [nqq - 1 - q for q in measured]
    drop = tuple(ax for ax in range(nqq) if ax not in keep)
    T = T.sum(axis=drop) if drop else T
    # reorder so that axes are measured[::-1] (little endian index over 'measured')
    order = sorted(keep, reverse=False)
    # after sum, remaining axes are in increasing original-axis order -> qubits in decreasing order
    return T.reshape(-1), [nqq - 1 - ax for ax in order]

def readout(p, qubits_order, pm, invert=False):
    T = p.reshape((2,) * len(qubits_order))
    Cm = np.array([[1 - pm, pm], [pm, 1 - pm]])
    if invert: Cm = np.linalg.inv(Cm)
    for ax in range(len(qubits_order)):
        T = np.moveaxis(np.tensordot(Cm, T, axes=([1], [ax])), 0, ax)
    return T.reshape(-1)

def expect_D(p, qorder):                  # qorder: qubit of each axis (MSB first)
    T = p.reshape((2,) * len(qorder)); val = 0.0
    for idx in np.ndindex(*T.shape):
        bits = {q: b for q, b in zip(qorder, idx)}
        i = sum(bits[q] << q for q in range(nq))
        val += T[idx] * d[i]
    return val

def expect_P(p, qorder):
    T = p.reshape((2,) * len(qorder)); val = 0.0
    for idx in np.ndindex(*T.shape):
        bits = dict(zip(qorder, idx))
        jj = sum(bits[q] << q for q in range(n))
        if jj == 0: continue
        sign = 1 if bits[COMP] == 0 else -1
        val += T[idx] * sign * Up[jj - 1] / 2
    return val

# ---------------------------------------------------------------- circuits
basis = ["cx", "u"]
qcD = transpile(dissipation(), basis_gates=basis, optimization_level=1)
qcP = transpile(production(lambda qc: ansatz(qc, list(range(r)) + [COMP], theta)), basis_gates=basis, optimization_level=1)
PKc = PK[:K, K:]; m1, m2 = np.unravel_index(np.argmax(np.abs(PKc)), PKc.shape)
qcC = transpile(production(lambda qc: calib_prep(qc, m1, m2)), basis_gates=basis, optimization_level=1)
measD = list(range(nq)); measP = list(range(n)) + [COMP]
cx = {k: dict(v.count_ops()).get("cx", 0) for k, v in [("D", qcD), ("P", qcP), ("C", qcC)]}
#print("CNOTs", cx, "calibration pair", m1, m2, "PK entry", PKc[m1, m2])

# noiseless checks
pD, oD = probs(qcD, 0, 0, measD); pP, oP = probs(qcP, 0, 0, measP); pC, oC = probs(qcC, 0, 0, measP)
D0, P0, C0 = expect_D(pD, oD), expect_P(pP, oP), expect_P(pC, oC)
#print("noiseless: <D>", D0, "exact", c @ (d * c), " <P>", P0, "exact", c @ PK @ c, " calib <P>", C0, "exact", PKc[m1, m2])
R0 = D0 / -P0
#print("noiseless ratio", R0, "Re_K", ReK, "rel", (R0 - ReK) / ReK)

