"""Resource model for d-dimensional problems from the compiled one-dimensional pieces.

Per direction (n position qubits, K = 2^r modes):
  C_dir(n, r) = C_DST(n) + s * (n + 2 - k) * c_k        (production setting, component-controlled correction)
  C_DST(n): exact DST-I with Fourier-space increments (measured, ~5 n^2);  k = r, s = 4 staircases (5 for r = 3),
  c_k = CNOTs of a generic real k-qubit gate (Qiskit synthesis: 3:18, 4:95, 5:423).
3D (d = 3), c = 3 fields (2 component qubits), n = r + 4.
"""
import json, numpy as np
dst = {r["n"]: r["cx"] for r in json.load(open("./m5/results_dst_circuit_draper.json"))}
fit = np.polyfit(list(dst), list(dst.values()), 2)
C_DST = lambda n: dst.get(n, int(round(np.polyval(fit, n))))
ck = {3: 18, 4: 95, 5: 423}
def C_dir(n, r, s=4):
    k = r                                   # compiled: 8, 16, 32 modes need 3-, 4-, 5-qubit gates
    s = 5 if r == 3 else 4                  # staircases needed for column error < 1e-3
    return C_DST(n) + s * (n + 2 - k) * ck[k]
rows = []
for d, c in [(1, 2), (2, 2), (3, 3)]:
    for r in [3, 4, 5]:
        n = r + 4
        qv = int(np.ceil(np.log2(c))) + d * r
        qm = int(np.ceil(np.log2(c))) + d * n + 1
        cn = d * C_dir(n, r)
        modes = c * (2 ** r) ** d
        rows.append({"d": d, "fields": c, "r": r, "K": 2 ** r, "n": n, "variational_qubits": qv, "measurement_qubits": qm,
                     "cnot_production_circuit": cn, "classical_unknowns": modes, "dense_flops": float(modes) ** 3,
                     "dense_memory_GB": 8 * float(modes) ** 2 / 1e9})
        print(rows[-1])
print("C_DST fit", fit, [C_DST(n) for n in range(7, 11)])
json.dump(rows, open("./m5/results_resource.json", "w"), indent=1)
