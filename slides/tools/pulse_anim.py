import numpy as np, sys
out=sys.argv[1]
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'gen_lib.py')).read())
def karma(e,n,k=10.):
    h=(1-np.tanh(e-1.75))*e*e/2; f=-e+(1.5414-n**4)*h
    s=0.5*(1+np.tanh(k*(e-1.0))); em=np.exp(-0.8); r=(1-(1-em)*n)/(1-em)
    return f/2.5, (r*s-(1-s)*n)/200.
g=G(0,120,35,4); A=g.d2hat(); x=g.x[1:-1]; D=1.171
full=lambda v: np.r_[g.bc[0]@v, v, g.bc[1]@v]
def run(method,dt,saves):
    e=np.where(x<10,3.0,0.0); n=np.zeros_like(x); res={}
    M=np.linalg.inv(np.eye(len(x))-dt*D*A)
    for k in range(int(round(max(saves)/dt))+1):
        tt=k*dt
        for s in saves:
            if abs(tt-s)<dt/2: res[s]=(full(e.copy()),full(n.copy()))
        fe,gn=karma(e,n)
        e2 = e+dt*(D*A@e+fe) if method=='cmd' else M@(e+dt*fe)
        n=n+dt*gn; e=e2
    return res
saves=list(range(0,301,6))
for m,dt in (('cmd',0.05),('sicmd',0.5)):
    r=run(m,dt,saves)
    cols=[g.x]+[r[s][0] for s in saves]+[r[s][1] for s in saves]
    np.savetxt(f"{out}/anim_{m}.dat",np.c_[tuple(cols)],header="x "+" ".join(f"e{s}" for s in saves)+" "+" ".join(f"n{s}" for s in saves),comments="",fmt="%.4g")
print(len(saves))
