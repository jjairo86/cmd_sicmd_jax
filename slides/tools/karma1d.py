import numpy as np, sys
sys.argv=[sys.argv[0]]+sys.argv[1:]
out=sys.argv[1]
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'gen_lib.py')).read())
def karma(e,n,k=10.):
    h=(1-np.tanh(e-1.75))*e*e/2; f=-e+(1.5414-n**4)*h
    s=0.5*(1+np.tanh(k*(e-1.0))); em=np.exp(-0.8); r=(1-(1-em)*n)/(1-em)
    g=r*s-(1-s)*n; return f/2.5, g/200.
g=G(0,120,35,4); A=g.d2hat(); x=g.x[1:-1]; D=1.171
def full(v): return np.r_[g.bc[0]@v, v, g.bc[1]@v]
def run(method,dt,T,saves):
    e=np.where(x<10,3.0,0.0); n=np.zeros_like(x); t=0; res={}
    M=np.linalg.inv(np.eye(len(x))-dt*D*A)
    nsteps=int(round(T/dt))
    for k in range(nsteps+1):
        tt=k*dt
        for s in saves:
            if abs(tt-s)<dt/2: res[s]=full(e.copy())
        fe,gn=karma(e,n)
        if method=='cmd': e2=e+dt*(D*A@e+fe)
        else: e2=M@(e+dt*fe)
        n=n+dt*gn; e=e2
        if not np.all(np.isfinite(e)) or np.abs(e).max()>1e12: 
            res['blow']=tt; break
    return res
saves=[0,25,50,75,100,125]
r=run('sicmd',0.5,125,saves)
np.savetxt(f"{out}/pulse_sicmd.dat",np.c_[g.x,*[r[s] for s in saves]],header="x "+" ".join(f"t{s}" for s in saves),comments="",fmt="%.5g")
r=run('cmd',0.05,125,saves)
np.savetxt(f"{out}/pulse_cmd.dat",np.c_[g.x,*[r[s] for s in saves]],header="x "+" ".join(f"t{s}" for s in saves),comments="",fmt="%.5g")
# instability: dt above limit 0.730
for dt in (0.70,0.80):
    sv=[0,dt*4,dt*8,dt*12,dt*15,dt*17]
    sv=[round(s,6) for s in sv]
    rr=run('cmd',dt,dt*18,sv)
    print(dt,'blow' ,rr.get('blow'), [np.abs(rr[s]).max() for s in sv if s in rr])
    np.savetxt(f"{out}/unstable_{int(dt*100)}.dat",np.c_[g.x,*[rr[s] for s in sv]],header="x f0 f1 f2 f3 f4 f5",comments="",fmt="%.5g")
# front position vs time & speed for sicmd various dt
for dt in (0.1,0.5,1.0,2.0,3.0,3.5):
    rr=run('sicmd',dt,60,[60]); e=rr[60]; i=np.where(e>1.0)[0]
    print('sicmd dt',dt,'front at t=60:', g.x[i.max()] if len(i) else None)
rr=run('cmd',0.05,60,[60]); e=rr[60]; i=np.where(e>1.0)[0]; print('cmd ref front', g.x[i.max()])
