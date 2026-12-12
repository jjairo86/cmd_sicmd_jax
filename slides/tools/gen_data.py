import numpy as np, scipy.sparse as sp, sys
out = sys.argv[1]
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
# 1. spectral radius vs N for several nc, L=120
with open(f"{out}/rho.dat","w") as f:
    f.write("nc ni np h rho dtcmd\n")
    for nc in (4,6,8,12):
        for ni in [2,4,8,16,32,64]:
            g=G(0,120,ni,nc)
            if g.np_>800: continue
            ev=np.linalg.eigvals(g.d2hat()); r=np.abs(ev).max()
            f.write(f"{nc} {ni} {g.np_} {120/(g.np_-1):.6g} {r:.6g} {2/(1.171*r):.6g}\n")
# 2. eigenvalues for one grid
g=G(0,120,10,8); ev=np.linalg.eigvals(g.d2hat())
np.savetxt(f"{out}/eig.dat",np.c_[ev.real,ev.imag],header="re im",comments="")
print("max imag",np.abs(ev.imag).max(),"max re",ev.real.max(), "min re", ev.real.min())
# 3. convergence of D2hat on u=cos(pi x/L)+0.3cos(3pi x / L) with fixed L, vs N
L=120.
u=lambda x: np.cos(np.pi*x/L)*np.exp(np.cos(2*np.pi*x/L))
from numpy.polynomial import chebyshev
def uxx(x,h=1e-4):
    # exact second derivative via sympy-free complex? do analytic
    k=np.pi/L; c=np.cos(k*x); s=np.sin(k*x); E=np.exp(np.cos(2*k*x)); s2=np.sin(2*k*x); c2=np.cos(2*k*x)
    # u = c*E ; u' = -k s E + c*E*(-2k s2)
    # do symbolic by finite composition
    du = -k*s*E + c*E*(-2*k*s2)
    d2 = (-k*k*c*E) + (-k*s)*E*(-2*k*s2)*2 + c*E*((-2*k*s2)**2) + c*E*(-4*k*k*c2)
    return d2
with open(f"{out}/conv.dat","w") as f:
    f.write("nc ni np err\n")
    for nc in (4,6,8,12,16):
        for ni in [1,2,3,4,6,8,12,16,24,32,48,64]:
            if nc==4 and ni==1: continue
            g=G(0,L,ni,nc)
            if g.np_>900: continue
            xi=g.x[1:-1]; e=np.abs(g.d2hat()@u(xi)-uxx(xi)).max()
            f.write(f"{nc} {ni} {g.np_} {max(e,1e-16):.6e}\n")
# 4. sparsity of D2hat (ni=5,nc=6)
g=G(0,1,5,6); A=g.d2hat(); r,c=np.nonzero(np.abs(A)>1e-12)
np.savetxt(f"{out}/spy.dat",np.c_[c,r],fmt="%d",header="c r",comments="")
print("spy n",A.shape)
# 5. grid points ni=3 nc=6 for tikz
g=G(0,10,3,6); print("x",np.round(g.x,4).tolist()); print("win",g.win.tolist())
# 6. condition / amplification with SICMD: eigenvalues of (I - dt D d2hat)^-1
g=G(0,120,35,4); ev=np.linalg.eigvals(g.d2hat()); print("Np", g.np_, "rho", np.abs(ev).max(), "dtcmd",2/(1.171*np.abs(ev).max()))
g=G(0,120,10,16); ev=np.linalg.eigvals(g.d2hat()); print("Np", g.np_, "rho", np.abs(ev).max(), "dtcmd",2/(1.171*np.abs(ev).max()))
# 7. Lobatto spacing min vs nc
for nc in (4,6,8,12,16): z=lob(nc); print(nc, "min gap", np.diff(z).min(), "max gap", np.diff(z).max())
# 8. single domain rho vs N
with open(f"{out}/rho1.dat","w") as f:
    f.write("np rho\n")
    for nc in (6,10,14,18,26,34,50,66):
        g=G(0,120,1,nc); f.write(f"{g.np_} {np.abs(np.linalg.eigvals(g.d2hat())).max():.6g}\n")

# 9. per-Nc split files used by the plots
for n in (4,6,8,12):
    rows=[l for l in open(f"{out}/rho.dat") if l.startswith(f"{n} ") or l.startswith("nc")]
    open(f"{out}/rho{n}.dat","w").writelines(rows)
for n in (4,6,8,12,16):
    rows=[l for l in open(f"{out}/conv.dat") if l.startswith(f"{n} ") or l.startswith("nc")]
    open(f"{out}/conv{n}.dat","w").writelines(rows)
# 10. helix angle through the wall: linear vs bayer (1-D angle model, beta = 0)
e=np.linspace(0,1,401)
wrap=lambda a: 90-np.mod(90-a,180)
lin=60*(1-e)-60*e; d=lin-60
bay=wrap(np.where(np.abs(d)<=90, 60+e*d, 60+e*(d+180)))
with open(f"{out}/helix.dat","w") as f:
    f.write("e lin bayer\n")
    for i in range(len(e)):
        if i>0 and abs(bay[i]-bay[i-1])>30: f.write("nan nan nan\n")
        f.write(f"{e[i]:.4f} {lin[i]:.4f} {bay[i]:.4f}\n")
