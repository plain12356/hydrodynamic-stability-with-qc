"""Exact QFT-based DST-I circuit (Klappenecker-Roetteler construction) on n+1 qubits.

Grid for circuits: N = 2^n - 1 interior points on register states |1>..|2^n-1>, |0> = wall (amplitude 0).
S_jk = sqrt(2/2^n) sin(pi j k / 2^n).  Circuit: ancilla a (qubit n) -> |->, controlled negation j -> -j mod 2^n,
QFT on n+1 qubits, controlled negation, ancilla back to |0>.  Verified against S; CNOT counts after transpilation.
"""
import sys, json
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, MCXGate
from qiskit.quantum_info import Operator

def increment(qc, qubits, ctrl=None):
    """|j> -> |j+1 mod 2^m> on qubits (little endian), optionally controlled on ctrl."""
    m = len(qubits)
    for i in reversed(range(m)):
        controls = ([ctrl] if ctrl is not None else []) + list(qubits[:i])
        if len(controls) == 0:
            qc.x(qubits[i])
        elif len(controls) == 1:
            qc.cx(controls[0], qubits[i])
        else:
            qc.append(MCXGate(len(controls)), controls + [qubits[i]])

def dst1_circuit(n, approx=0):
    qc = QuantumCircuit(n + 1)
    a = n; reg = list(range(n))
    qc.x(a); qc.h(a)
    for q in reg: qc.cx(a, q)           # controlled bitwise NOT
    increment(qc, reg, ctrl=a)          # controlled +1  -> controlled negation mod 2^n
    qc.append(QFTGate(n + 1), list(range(n + 1)))
    for q in reg: qc.cx(a, q)
    increment(qc, reg, ctrl=a)
    qc.h(a); qc.x(a)
    return qc

def S_matrix(n):
    M = 2 ** n
    j = np.arange(1, M)
    return np.sqrt(2 / M) * np.sin(np.pi * np.outer(j, j) / M)

if __name__ == "__main__" and "--draper" not in sys.argv:
    out = []
    for n in range(2, 11):
        qc = dst1_circuit(n)
        if n <= 7:
            U = Operator(qc).data            # little endian: index = sum q_i 2^i, ancilla is bit n
            M = 2 ** n
            blk = U[:M, :M][1:, 1:]          # a=0 in, a=0 out, register index 1..M-1
            ph = blk[0, 0] / S_matrix(n)[0, 0]
            err = np.abs(blk / ph - S_matrix(n)).max()
            leak = np.abs(U[M:, 1:M]).max()  # amplitude to a=1 for wall-free inputs
        else:
            err = leak = None
        t = transpile(qc, basis_gates=["cx", "u"], optimization_level=3, seed_transpiler=1)
        ops = t.count_ops()
        row = {"n": n, "qubits": n + 1, "cx": int(ops.get("cx", 0)), "u": int(ops.get("u", 0)), "depth": t.depth(),
               "max_err": err, "leak": leak}
        # approximate QFT variant: drop rotations below pi/2^m with m = ceil(log2 n) + 3
        out.append(row)
        print(row, flush=True)
    json.dump(out, open("./m5/results_dst_circuit.json", "w"), indent=1, default=float)


def draper_increment(qc, reg, ctrl):
    """controlled |j> -> |j+1 mod 2^m| via Fourier-space addition (Draper)."""
    from qiskit.circuit.library import QFTGate
    m = len(reg)
    qc.append(QFTGate(m), reg)
    for i, q in enumerate(reg):        # after QFT (with swaps) qubit i carries phase 2pi * 2^i / 2^m per unit added
        qc.cp(2 * np.pi * 2 ** i / 2 ** m, ctrl, q)
    qc.append(QFTGate(m).inverse(), reg)

def dst1_circuit_draper(n):
    qc = QuantumCircuit(n + 1)
    a = n; reg = list(range(n))
    qc.x(a); qc.h(a)
    for q in reg: qc.cx(a, q)
    draper_increment(qc, reg, a)
    qc.append(QFTGate(n + 1), list(range(n + 1)))
    for q in reg: qc.cx(a, q)
    draper_increment(qc, reg, a)
    qc.h(a); qc.x(a)
    return qc


if __name__ == "__main__" and "--draper" in sys.argv:
    # The same DST-I with the controlled increments done in Fourier space (Draper), used in the paper.
    out = []
    for n in range(2, 11):
        qc = dst1_circuit_draper(n)
        row = {"n": n}
        t = transpile(qc, basis_gates=["cx", "u"], optimization_level=3, seed_transpiler=1)
        ops = t.count_ops()
        row.update({"cx": int(ops.get("cx", 0)), "u": int(ops.get("u", 0)), "depth": t.depth()})
        if n <= 7:
            U = Operator(qc).data
            M = 2 ** n
            blk = U[:M, :M][1:, 1:]
            ph = blk[0, 0] / S_matrix(n)[0, 0]
            row["max_err"] = float(np.abs(blk / ph - S_matrix(n)).max())
        out.append(row)
        print(row, flush=True)
    json.dump(out, open("./m5/results_dst_circuit_draper.json", "w"), indent=1, default=float)
