import numpy as np, scipy.sparse as sp, sys
def lob(nc):
    n=nc-1; z=-np.cos(np.pi*np.arange(nc)/n); return 0.5*(z-z[::-1])
def dm(nc):
    z=lob(nc); c=np.ones(nc); c[0]=c[-1]=2; c*=(-1.0)**np.arange(nc)
    dz=z[:,None]-z[None,:]; d1=(c[:,None]/c[None,:])/(dz+np.eye(nc)); np.fill_diagonal(d1,0); np.fill_diagonal(d1,-d1.sum(1))
    d2=d1@d1; np.fill_diagonal(d2,0); np.fill_diagonal(d2,-d2.sum(1)); return d1,d2
class G:
    def __init__(s,a,b,ni,nc):
        z=lob(nc); sh=0.5*(z[nc-2]+1); s.ell=(b-a)/((ni-1)*sh+1); s.np_=(nc-2)*ni+2
        s.win=(np.arange(ni)*(nc-2))[:,None]+np.arange(nc)[None,:]
        x=np.empty(s.np_)
        for mu in range(ni): x[s.win[mu]]=a+mu*sh*s.ell+0.5*s.ell*(z+1)
        x[0],x[-1]=a,b; s.x=x; s.ni,s.nc=ni,nc
        d1,d2=dm(nc); s.d1=d1*2/s.ell; s.d2=d2*(2/s.ell)**2
        rows=np.zeros((2,s.np_)); rows[0,s.win[0]]=s.d1[0]; rows[1,s.win[-1]]=s.d1[-1]
        s.bc=-np.linalg.solve(rows[:,[0,s.np_-1]],rows[:,1:-1])
    def d2hat(s):
        n=s.np_-2; F=np.zeros((n,s.np_))
        for mu in range(s.ni):
            for i in range(1,s.nc-1): F[mu*(s.nc-2)+i-1,s.win[mu]]=s.d2[i]
        return F[:,1:-1]+F[:,[0,-1]]@s.bc
    def d1hat(s):
        n=s.np_-2; F=np.zeros((n,s.np_))
        for mu in range(s.ni):
            for i in range(1,s.nc-1): F[mu*(s.nc-2)+i-1,s.win[mu]]=s.d1[i]
        return F[:,1:-1]+F[:,[0,-1]]@s.bc
