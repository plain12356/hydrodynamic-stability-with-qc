import numpy as np, json
from cost import iso_cx, mcz_cx
from cauchy import columns
CB={1:0,2:3,3:18,4:95,5:423}   # paper's synthesis cost of generic real b-qubit gates (b=2: 3 CNOTs)
def rc_mps(psi, delta):
    """right-canonical MPS with per-cut truncation so that the total error <= delta; returns bond dims and tensors"""
    L=int(round(np.log2(len(psi)))); Bs=[None]*L; chi_r=1; cur=psi.reshape(-1,1); dims=[1]*(L+1)
    budget=delta**2/(L-1)
    for i in range(L,1,-1):
        cur=cur.reshape(2**(i-1),2*chi_r)
        U,s,Vt=np.linalg.svd(cur,full_matrices=False)
        tail=np.concatenate([np.cumsum((s**2)[::-1])[::-1],[0]])
        keep=max(1,int(np.argmax(tail<=budget))) if np.any(tail<=budget) else len(s)
        Bs[i-1]=Vt[:keep].reshape(keep,2,chi_r); cur=U[:,:keep]*s[:keep]; chi_r=keep; dims[i-1]=keep
    B=cur.reshape(1,2,chi_r); Bs[0]=B/np.linalg.norm(B)
    return Bs, dims
def contract(Bs):
    v=Bs[0].reshape(2,-1)
    for B in Bs[1:]:
        v=(v@B.reshape(B.shape[0],-1)).reshape(-1,B.shape[2])
    return v.reshape(-1)
def site_cost(cl,cr,model):
    # gate maps cl-dim bond (+fresh qubit) to (site qubit x cr-dim bond): needs span = ceil(log2(max(cl,2*cr))) qubits
    span=int(np.ceil(np.log2(max(cl*2, 2*cr, 2))))
    if model=='cb': return CB[span]
    k=1<<int(np.ceil(np.log2(cl)))
    return min(CB[span], iso_cx(span,k))
def plan(n,K,delta,model='iso'):
    mu,W=columns(n,K); M=2**n; L=n+1; tot=0; maxchi=0; errs=[]
    for j in range(K):
        w=np.zeros(M); w[1:]=W[:,j]
        u=np.zeros(2**L); u[M+j]=1/np.sqrt(2); u[:M]=-w/np.sqrt(2)
        Bs,d=rc_mps(u,delta); p=contract(Bs); errs.append(np.linalg.norm(p*np.sign(p@u)-u))
        c=sum(site_cost(Bs[i].shape[0],Bs[i].shape[2],model) for i in range(L))
        tot+=2*c+mcz_cx(n+1); maxchi=max(maxchi,max(d))
    return tot,max(errs),maxchi
if __name__=='__main__':
    res=[]
    for n in [5,7,9,10,11]:
        for K in [8,16,32,64,128]:
            if K>2**n//4: continue
            for model in ['iso']:
                t,e,c=plan(n,K,8e-4,model)
                print(f"n={n} K={K} model={model} CNOT {t} per-mode {t/K:.0f} max prep err {e:.1e} maxchi {c}",flush=True)
                res.append(dict(n=n,K=K,cx=t,prep_err=e,chi=c))
    json.dump(res,open('cost2.json','w'))
