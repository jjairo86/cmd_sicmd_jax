"""Data for the bidomain slides: spectra of the 1-D flux-form operator
G = D1z @ D1hat (used by the fast-diagonalisation preconditioner) and of D2hat."""
import os, sys
import numpy as np
out = sys.argv[1]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gen_lib.py')).read())

def d1_parts(g):
    n = g.np_ - 2; F = np.zeros((n, g.np_))
    for mu in range(g.ni):
        for i in range(1, g.nc - 1):
            F[mu * (g.nc - 2) + i - 1, g.win[mu]] = g.d1[i]
    return F[:, 1:-1] + F[:, [0, -1]] @ g.bc, F[:, 1:-1]

for nc in (6,):
    g = G(0, 60, 10, nc)
    d1h, d1z = d1_parts(g)
    ev = np.linalg.eigvals(d1z @ d1h)
    ev2 = np.linalg.eigvals(g.d2hat())
    a = np.sort(np.abs(ev.real)); b2 = np.sort(np.abs(ev2.real)); k = np.arange(len(a))
    np.savetxt(f"{out}/spec_sorted{nc}.dat", np.c_[k, a, b2, (k * np.pi / 60.0) ** 2],
               header="k flux d2 exact", comments="", fmt="%.6g")
    w, V = np.linalg.eig(d1z @ d1h); w2, V2 = np.linalg.eig(g.d2hat())
    print(nc, g.np_, "max|Im| flux", np.abs(ev.imag).max(), "n complex", int((np.abs(ev.imag) > 1e-8).sum()),
          "cond V flux", np.linalg.cond(V), "cond V d2", np.linalg.cond(V2))
