import numpy as np, json
from cauchy import columns
from cost2 import rc_mps, contract, site_cost
from cost import mcz_cx
from refl import apply_gate
def data(n,K):
    mu,W=columns(n,K); M=2**n; j=np.arange(1,M)
    S=np.sqrt(2/M)*np.sin(np.pi*np.outer(j,j)/M)
    return S, S@W
def run(n,K,verify=False):
    S,Phi=data(n,K); M=2**n; L=n+1; tot=0; mc=0; gates=[]
    for j in range(K):
        s=np.zeros(M); s[1:]=S[:,j]                       # DST image of |j+1>  (column j+1 of Phi_s)
        u=np.zeros(2**L); u[M:]=s/np.sqrt(2); u[1:M]=-Phi[:,j]/np.sqrt(2)
        Bs,d=rc_mps(u,1e-10); mc=max(mc,max(d))
        tot+=2*sum(site_cost(B.shape[0],B.shape[2],'iso') for B in Bs)+mcz_cx(n+1)
        if verify:
            from refl import mps_circuit
            gates.append(mps_circuit(u,8))
    err=None
    if verify:
        X=np.zeros((K,2**L))
        for j in range(K): X[j,M+1:]=S[:,j]               # after increment, flag set, DST: |f=1> s_{j+1}
        for g in gates:
            Y=X.copy()
            for (i,span,U) in reversed(g): Y=apply_gate(Y,L,i,span,U.T)
            Y[:,0]*=-1
            for (i,span,U) in g: Y=apply_gate(Y,L,i,span,U)
            X=Y
        T=np.zeros((K,2**L)); T[:,1:M]=Phi.T
        err=np.linalg.norm(X-T,axis=1).max()
    return tot,mc,err
if __name__=='__main__':
    res=[]
    for n in [5,7,9,10,11]:
        for K in [8,16,32,64,128]:
            if K>2**n//4: continue
            t,c,e=run(n,K,verify=(n<=9 and K<=32))
            print(f"n={n} K={K} CNOT(reflections) {t} per-mode {t/K:.0f} maxchi {c} column err {e}",flush=True)
            res.append(dict(n=n,K=K,cx=t,chi=c,err=e))
    json.dump(res,open('pos2.json','w'))
