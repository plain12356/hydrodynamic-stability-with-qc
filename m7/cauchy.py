import sys; sys.path.insert(0, "..")
import numpy as np
from scipy.optimize import brentq
BETA=2.043710799921921
def sector_data(n,beta=BETA):
    M=2**n; h=2.0/M; k=np.arange(1,M)
    a=np.sqrt(2/M)*np.sin(np.pi*k/M)
    ls=(2/h*np.sin(np.pi*k/(2*M)))**2
    lt=ls**2+2*beta**2*ls+beta**4
    rho=4*h**-4
    return M,k,a,lt,rho
def columns(n,K,beta=BETA):
    """first K clamped modes (ascending eigenvalue) in sine basis via Cauchy formula; returns (mu, W[N,K])"""
    M,k,a,lt,rho=sector_data(n,beta)
    out=[]
    for par in (1,0):   # odd k = symmetric modes
        m=(k%2==par); z=a[m]; l=lt[m]
        f=lambda mu: 1+rho*np.sum(z**2/(l-mu))
        for i in range(min(K,len(l)-1)):
            lo,hi=l[i],l[i+1]
            eps=1e-12*(hi-lo)
            mu=brentq(f,lo+eps,hi-eps,xtol=1e-15*hi,rtol=1e-15,maxiter=500)
            w=np.zeros(M-1); w[m]=z/(l-mu); w/=np.linalg.norm(w)
            w*=np.sign(w[np.argmax(np.abs(w))])
            out.append((mu,w))
    out.sort(key=lambda t:t[0])
    out=out[:K]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out]).T
def mps_bonds(vec,eps):
    n=int(np.log2(len(vec))); psi=vec.reshape([2]*n); dims=[]
    # left-to-right SVD, discarded weight per cut eps^2/(n-1)
    T=psi.reshape(1,-1); chi=1; err2=0
    for i in range(n-1):
        T=T.reshape(chi*2,-1)
        U,s,Vt=np.linalg.svd(T,full_matrices=False)
        tail=np.cumsum((s**2)[::-1])[::-1]
        keep=max(1,int(np.sum(tail>eps**2/(n-1))))
        err2+= (tail[keep] if keep<len(s) else 0)
        chi=keep; dims.append(chi)
        T=(np.diag(s[:keep])@Vt[:keep])
    return dims, np.sqrt(err2)
if __name__=='__main__':
    import scipy.linalg as la
    from qstab import d2_dirichlet,d4_clamped
    n=7;M=2**n;N=M-1;h=2/M;j=np.arange(1,M)
    S=np.sqrt(2/M)*np.sin(np.pi*np.outer(j,j)/M)
    L=-d2_dirichlet(N,h).toarray();Dv=d4_clamped(N,h).toarray()+2*BETA**2*L+BETA**4*np.eye(N)
    w,Phi=la.eigh(Dv);Phi=Phi*np.sign(Phi[0,:]);W=S.T@Phi
    mu,Wc=columns(n,16)
    print('mu err',np.abs(mu-w[:16]).max()/w[15],'col err',np.abs(np.abs(Wc)-np.abs(W[:,:16])).max())
    for n in [7,8,10,12,14]:
        mu,Wc=columns(n,64)
        for eps in [1e-3,1e-6]:
            res=[]
            for jj in [x for x in [0,1,3,7,15,31,63] if x<Wc.shape[1]]:
                v=np.zeros(2**n); v[1:]=Wc[:,jj]
                d,e=mps_bonds(v,eps); res.append(max(d))
            print(n,eps,res)
