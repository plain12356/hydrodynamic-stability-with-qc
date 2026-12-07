import numpy as np, json
from cauchy import columns
from cost2 import rc_mps, site_cost
from cost import mcz_cx
out={}
for n in [12,13,14]:
    M=2**n; idx=np.arange(1,M); costs=[]; chis=[]
    mu,W=columns(n,8)        # need only a few columns for the rank/cost check, plus check high j below
    for j in [0,1,3,7]:
        s=np.sqrt(2/M)*np.sin(np.pi*(j+1)*idx/M)
        phi=np.zeros(M-1)
        # position-space clamped mode = DST of the Cauchy column
        k=np.arange(1,M); 
        phi=np.sqrt(2/M)*np.sin(np.pi*np.outer(idx,k)/M)@W[:,j]
        u=np.zeros(2*M); u[M+1:]=s/np.sqrt(2); u[1:M]=-phi/np.sqrt(2)
        Bs,d=rc_mps(u,1e-10); chis.append(max(d))
        costs.append(2*sum(site_cost(B.shape[0],B.shape[2],'iso') for B in Bs)+mcz_cx(n+1))
    out[n]=dict(per_mode=costs,chi=chis); print(n,costs,chis,flush=True)
json.dump(out,open('permode.json','w'))
