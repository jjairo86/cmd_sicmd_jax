"""3-D scroll wave in the isotropic Karma model with SICMD + Douglas ADI
(or CMD / LOD), the 3-D version of ``karma_2d_spiral.py``.

A planar pulse from IC (4.12) travels in x.  At t = t* the half y >= L/2 is
reset to E = n = 0 for every z, so the broken front curls into a straight
scroll wave whose filament runs along z.  Use ``--twist`` to make the cut
height-dependent (the cut moves in y with z), which gives a twisted filament.

    python examples/karma_3d_scroll.py                           # 72x72x18, dt=0.1
    python examples/karma_3d_scroll.py --method cmd --dt 0.005
    python examples/karma_3d_scroll.py --ni 74 --niz 15 --dt 0.5 --solver banded

Output: a PNG with the E field on the bottom, middle and top z planes and on
the x-z plane through the middle of the domain, at the final time.
"""
from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import cmdjax as cj


def sig2(z):
    return (0.5 * (1.0 - np.tanh(0.5 * z))) ** 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ni", type=int, default=35, help="subdomains in x and y")
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--niz", type=int, default=8, help="subdomains in z")
    p.add_argument("--ncz", type=int, default=4)
    p.add_argument("--length", type=float, default=120.0)
    p.add_argument("--height", type=float, default=30.0)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--method", choices=["cmd", "sicmd"], default="sicmd")
    p.add_argument("--adi", choices=["douglas", "lod"], default="douglas")
    p.add_argument("--solver", choices=cj.BACKENDS, default="dense")
    p.add_argument("--re", type=float, default=0.9)
    p.add_argument("--t-break", type=float, default=200.0)
    p.add_argument("--t-end", type=float, default=1000.0)
    p.add_argument("--twist", type=float, default=0.0,
                   help="shift of the cut in y between bottom and top (space units)")
    p.add_argument("--out", default="karma_scroll_3d.png")
    args = p.parse_args()

    model = cj.Karma(re=args.re)
    gx = cj.Grid1D(0.0, args.length, args.ni, args.nc)
    gy = cj.Grid1D(0.0, args.length, args.ni, args.nc)
    gz = cj.Grid1D(0.0, args.height, args.niz, args.ncz)
    sim = cj.Simulation([gx, gy, gz], model, args.dt, method=args.method,
                        solver=args.solver, adi=args.adi)
    npts = gx.np_ * gy.np_ * gz.np_
    print(f"device={jax.devices()[0]}  grid={gx.np_}x{gy.np_}x{gz.np_} ({npts / 1e6:.2f} M pts)"
          f"  method={args.method}  adi={sim.adi}  solver={args.solver}  dt={args.dt}")

    X, Y, Z = sim.coords()
    state = (jnp.asarray(sig2(4 * (X - 5)) - sig2(4 * (X + 10))), jnp.full(sim.shape, 0.5))

    t0 = time.perf_counter()
    state, _ = sim.run(state, args.t_break)
    y_cut = 0.5 * args.length + args.twist * (Z / args.height - 0.5)
    rest = jnp.asarray(Y >= y_cut)
    state = tuple(jnp.where(rest, 0.0, s) for s in state)
    state, _ = sim.run(state, args.t_end - args.t_break)
    state[0].block_until_ready()
    wall = time.perf_counter() - t0
    steps = int(round(args.t_end / args.dt))
    print(f"{steps} steps in {wall:.2f}s ({1e3 * wall / steps:.3f} ms/step, incl. compile)")

    e = np.asarray(sim.full(state[0]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8),
                            gridspec_kw={"width_ratios": [1, 1, 1, 1.2]})
    kw = dict(vmin=0, vmax=2.3, cmap="viridis", shading="auto")
    for ax, k, name in zip(axs[:3], [0, gz.np_ // 2, gz.np_ - 1], ["bottom", "middle", "top"]):
        im = ax.pcolormesh(gx.x, gy.x, e[:, :, k].T, **kw)
        ax.contour(gx.x, gy.x, e[:, :, k].T, levels=[1.0], colors="w", linewidths=0.7)
        ax.set_title(f"z = {gz.x[k]:.1f} ({name})")
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    j = gy.np_ // 2
    axs[3].pcolormesh(gx.x, gz.x, e[:, j, :].T, **kw)
    axs[3].set_title(f"x-z plane, y = {gy.x[j]:.1f}")
    axs[3].set_xlabel("x")
    axs[3].set_ylabel("z")
    fig.colorbar(im, ax=axs, shrink=0.8, label="E")
    fig.suptitle(f"Karma 3-D, {args.method.upper()} {gx.np_}x{gy.np_}x{gz.np_}, "
                 f"dt={args.dt}, t={args.t_end:g}")
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
