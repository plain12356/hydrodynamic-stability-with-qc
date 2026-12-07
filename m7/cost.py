import numpy as np, json, sys
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import Isometry
from refl import mps_circuit, prep_state, apply_gate
from cauchy import columns
tab=json.load(open('cx_table.json'))['iso']
rng=np.random.default_rng(0)
def cx(qc):
    t=transpile(qc,basis_gates=['cx','u'],optimization_level=3,seed_transpiler=1); return t.count_ops().get('cx',0)
def iso_cx(span,cl):
    key=f"{span},{cl}"
    if key not in tab:
        Q,_=np.linalg.qr(rng.normal(size=(2**span,cl))); qc=QuantumCircuit(span); qc.append(Isometry(Q,0,0),list(range(span))); tab[key]=cx(qc)
    return tab[key]
mczc={}
def mcz_cx(nctrl):  # Z on |1..1> of nctrl+1 qubits using one clean ancilla
    if nctrl not in mczc:
        qc=QuantumCircuit(nctrl+2); t=nctrl; qc.h(t); qc.mcx(list(range(nctrl)),t,ancilla_qubits=[nctrl+1],mode='recursion'); qc.h(t); mczc[nctrl]=cx(qc)
    return mczc[nctrl]
def gate_cost(g):
    tot=0
    for (i,span,U) in g:
        # number of active input columns = left bond dim: count nonzero-norm columns used. U is full unitary; isometry columns = cl
        tot+=0
    return tot
def plan(n,K,delta):
    mu,W=columns(n,K); M=2**n; L=n+1
    preps=[]; cost=0; chis=[]
    for j in range(K):
        w=np.zeros(M); w[1:]=W[:,j]
        u=np.zeros(2**L); u[M+j]=1/np.sqrt(2); u[:M]=-w/np.sqrt(2)
        for chi in [2,3,4,5,6,8,12,16]:
            g=mps_circuit(u,chi); p=prep_state(g,L); p*=np.sign(p@u)
            if np.linalg.norm(p-u)<=delta: break
        preps.append(g); chis.append(chi)
        # cost: each gate is an isometry with cl columns; recover cl from bond dims of the truncated mps
        c=0
        for (i,span,U) in g:
            # columns used = number of distinct inputs = left bond (stored implicitly): count columns of U that map to nonzero B... approximate with min(chi,2**(span-1)) for interior
            cl = 1 if i==1 else min(chi, 2**(i-1), 2**(L-i+1))
            cl=min(cl,2**(span-1)) if span>1 else 1
            cl=1<<int(np.ceil(np.log2(cl)))
            c+=iso_cx(span, cl)
        cost+=2*c + mcz_cx(n+2)          # P, P^T, reflection about |c=1,f=0,0^n> (n+2 qubits => n+1 controls + target)
    # simulate full correction for column error
    X=np.zeros((K,2**L))
    for j in range(K): X[j,M+j]=1
    for g in preps:
        Y=X.copy()
        for (i,span,U) in reversed(g): Y=apply_gate(Y,L,i,span,U.T)
        Y[:,0]*=-1
        for (i,span,U) in g: Y=apply_gate(Y,L,i,span,U)
        X=Y
    T=np.zeros((K,2**L)); T[:,1:M]=W[:,:K].T
    ce=np.linalg.norm(X-T*np.sign(np.sum(X*T,axis=1,keepdims=True)),axis=1).max()
    return cost, ce, max(chis)
if __name__=='__main__':
    out=[]
    for n in [5,7,9,10]:
        for K in [8,16,32,64]:
            if K>2**n//2: continue
            cost,ce,chi=plan(n,K,6e-4)
            # u-branch: controlled increment on r+1 low bits, controlled on c=0, plus CNOT c->f
            print(f"n={n} K={K}  CNOTs(reflections) {cost}  col err {ce:.1e}  max chi {chi}  per-refl {cost/K:.0f}",flush=True)
            out.append(dict(n=n,K=K,cx=cost,colerr=ce,chi=chi))
    json.dump(out,open('cost.json','w'))
    print('mcz',mczc)
