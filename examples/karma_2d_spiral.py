"""2-D spiral wave in the Karma model with SICMD + ADI (thesis Sec. 4.6).

Protocol of Rodriguez-Padilla & Olmos-Liceaga (2018), Sec. 7.1: a planar
pulse from IC (4.12) travels in x; at t = t* the upper half of the domain
(y index >= Np/2) is reset to E = n = 0 so that the broken front curls into a
spiral.  Parameters as in Fig. 4.5: Re = 0.9, M = 4, domain [0,120]^2.

    python examples/karma_2d_spiral.py                       # 70x70, dt=0.1
    python examples/karma_2d_spiral.py --ni 74 --dt 1.0 --method sicmd --adi lod
    python examples/karma_2d_spiral.py --method cmd --ni 25 --nc 8 --dt 0.01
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
    p.add_argument("--ni", type=int, default=35)
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--method", choices=["cmd", "sicmd"], default="sicmd")
    p.add_argument("--adi", choices=["pr", "lod"], default="pr")
    p.add_argument("--solver", choices=cj.BACKENDS, default="dense")
    p.add_argument("--t-break", type=float, default=200.0)
    p.add_argument("--t-end", type=float, default=1700.0)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--out", default="karma_spiral.png")
    args = p.parse_args()

    model = cj.Karma(re=0.9)
    gx = cj.Grid1D(0.0, 120.0, args.ni, args.nc)
    gy = cj.Grid1D(0.0, 120.0, args.ni, args.nc)
    sim = cj.Simulation([gx, gy], model, args.dt, method=args.method,
                        solver=args.solver, adi=args.adi)
    print(f"device={jax.devices()[0]}  grid={gx.np_}x{gy.np_}  method={args.method}"
          f"  adi={args.adi}  solver={args.solver}  dt={args.dt}")

    x, _ = sim.coords()
    e0 = sig2(4 * (x - 5)) - sig2(4 * (x + 10))
    state = (jnp.asarray(e0), jnp.full(sim.shape, 0.5))

    t0 = time.perf_counter()
    state, _ = sim.run(state, args.t_break)
    # break the wave: upper half (global y index >= Np/2) set to rest
    jcut = gy.np_ // 2 - 1  # interior index of global index Np/2
    state = tuple(s.at[:, jcut:].set(0.0) for s in state)

    times = np.linspace(args.t_break, args.t_end, args.frames + 1)[1:]
    frames, t_now = [], args.t_break
    for t in times:
        state, _ = sim.run(state, t - t_now)
        t_now = t
        frames.append((t, np.asarray(sim.full(state[0]))))
    state[0].block_until_ready()
    wall = time.perf_counter() - t0
    steps = int(round(args.t_end / args.dt))
    print(f"{steps} steps in {wall:.2f}s ({1e3 * wall / steps:.3f} ms/step, incl. compile)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X, Y = np.meshgrid(gx.x, gy.x, indexing="ij")
    ncol = min(3, len(frames))
    nrow = -(-len(frames) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow), squeeze=False)
    for ax, (t, e) in zip(axs.flat, frames):
        im = ax.pcolormesh(X, Y, e, shading="auto", vmin=0, vmax=2.3, cmap="viridis")
        ax.contour(X, Y, e, levels=[1.0], colors="w", linewidths=0.8)
        ax.set_title(f"E, t = {t:g}")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axs.flat)[len(frames):]:
        ax.axis("off")
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.suptitle(f"Karma, {args.method.upper()} {gx.np_}x{gy.np_}, dt={args.dt}")
    fig.savefig(args.out, dpi=120)
    print("saved", args.out)


if __name__ == "__main__":
    main()
