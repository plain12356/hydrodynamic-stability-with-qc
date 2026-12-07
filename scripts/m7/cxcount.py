import numpy as np, json
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import Isometry, ZGate, MCXGate
def cx(qc): 
    t=transpile(qc,basis_gates=['cx','u'],optimization_level=3,seed_transpiler=1); return t.count_ops().get('cx',0)
rng=np.random.default_rng(0); res={}
for span in [1,2,3,4]:
    for cl in [1,2,4,8]:
        if cl>2**(span-1) and not (span==1): continue
        if cl>2**span: continue
        A=rng.normal(size=(2**span,cl)); Q,_=np.linalg.qr(A)
        qc=QuantumCircuit(span); qc.append(Isometry(Q,0,0),list(range(span)))
        # Isometry acts on inputs |b>_low bits; ok for counting
        res[f"{span},{cl}"]=cx(qc)
print('isometry cx',res)
mcz={}
for nq in [5,7,9,11,13]:
    qc=QuantumCircuit(nq); qc.h(nq-1); qc.mcx(list(range(nq-1)),nq-1); qc.h(nq-1); mcz[nq]=cx(qc)
print('mcz cx (nq qubits)',mcz)
json.dump({'iso':res,'mcz':mcz},open('cx_table.json','w'))
