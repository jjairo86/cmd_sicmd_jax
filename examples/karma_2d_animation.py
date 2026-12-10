"""Animate the 2-D Karma spiral wave (SICMD + ADI or CMD).

Same broken-front protocol as ``karma_2d_spiral.py`` (2018 paper, Sec. 7.1):
a planar pulse from IC (4.12) travels in x; at t = t* the upper half of the
domain is reset to E = n = 0 and the free end curls into a spiral.

The simulation runs on the JAX device in compiled chunks between frames; only
the frames are copied to the host.  Output format follows the file
extension: ``.mp4`` (needs ffmpeg) or ``.gif`` (Pillow).  If ffmpeg is not
installed an ``.mp4`` request falls back to ``.gif``.

    python examples/karma_2d_animation.py                          # 72x72, dt=0.1
    python examples/karma_2d_animation.py --show-n --out spiral.gif
    python examples/karma_2d_animation.py --ni 74 --dt 0.5 --frame-every 5 --t-end 3000
"""
from __future__ import annotations

import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

import cmdjax as cj


def sig2(z):
    return (0.5 * (1.0 - np.tanh(0.5 * z))) ** 2


def simulate(args):
    model = cj.Karma(re=args.re)
    gx = cj.Grid1D(0.0, args.length, args.ni, args.nc)
    gy = cj.Grid1D(0.0, args.length, args.ni, args.nc)
    sim = cj.Simulation([gx, gy], model, args.dt, method=args.method,
                        solver=args.solver, adi=args.adi)
    print(f"device={jax.devices()[0]}  grid={gx.np_}x{gy.np_}  method={args.method}"
          f"  adi={args.adi}  solver={args.solver}  dt={args.dt}")

    x, _ = sim.coords()
    state = (jnp.asarray(sig2(4 * (x - 5)) - sig2(4 * (x + 10))), jnp.full(sim.shape, 0.5))

    def grab(st):
        e = np.asarray(sim.full(st[0]))
        n = np.asarray(st[1]) if args.show_n else None
        return e, n

    steps_frame = max(1, int(round(args.frame_every / args.dt)))
    steps_break = int(round(args.t_break / args.dt))
    steps_total = int(round(args.t_end / args.dt))
    jcut = gy.np_ // 2 - 1  # interior index of global index Np/2

    frames, step = [(0.0, *grab(state))], 0
    t0 = time.perf_counter()
    while step < steps_total:
        k = steps_frame
        if step < steps_break <= step + k:  # land exactly on the break time
            k = steps_break - step
        k = min(k, steps_total - step)
        state = sim.advance(state, k)
        step += k
        if step == steps_break:
            state = tuple(s.at[:, jcut:].set(0.0) for s in state)
        if step % steps_frame == 0 or step == steps_total:
            frames.append((step * args.dt, *grab(state)))
            print(f"\r  t = {step * args.dt:8.1f} / {args.t_end:g}  ({len(frames)} frames)",
                  end="", flush=True)
    wall = time.perf_counter() - t0
    print(f"\n{steps_total} steps in {wall:.2f}s ({1e3 * wall / max(steps_total, 1):.3f} ms/step)")
    return gx, gy, frames


def render(args, gx, gy, frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt

    out = args.out
    if out.endswith(".mp4") and not animation.writers.is_available("ffmpeg"):
        out = os.path.splitext(out)[0] + ".gif"
        print("ffmpeg not found; writing", out)

    extent = [gx.a, gx.b, gy.a, gy.b]
    ncols = 2 if args.show_n else 1
    fig, axs = plt.subplots(1, ncols, figsize=(4.6 * ncols, 4.4), squeeze=False)
    axs = axs[0]
    _, e0, n0 = frames[0]
    im_e = axs[0].imshow(e0.T, origin="lower", extent=extent, vmin=0, vmax=2.3,
                         cmap="viridis", interpolation="bilinear")
    axs[0].set_title("E")
    fig.colorbar(im_e, ax=axs[0], shrink=0.8)
    contour = [axs[0].contour(gx.x, gy.x, e0.T, levels=[1.0], colors="w", linewidths=0.8)]
    if args.show_n:
        ext_i = [gx.x[1], gx.x[-2], gy.x[1], gy.x[-2]]
        im_n = axs[1].imshow(n0.T, origin="lower", extent=ext_i, vmin=0, vmax=1.0,
                             cmap="magma", interpolation="bilinear")
        axs[1].set_title("n")
        fig.colorbar(im_n, ax=axs[1], shrink=0.8)
    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    title = fig.suptitle("")
    fig.tight_layout()

    def update(i):
        t, e, n = frames[i]
        im_e.set_data(e.T)
        contour[0].remove()
        contour[0] = axs[0].contour(gx.x, gy.x, e.T, levels=[1.0], colors="w", linewidths=0.8)
        if args.show_n:
            im_n.set_data(n.T)
        title.set_text(f"Karma {args.method.upper()}  {gx.np_}x{gy.np_}  dt={args.dt}   t = {t:7.1f}")
        return [im_e, title]

    anim = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)
    writer = "ffmpeg" if out.endswith(".mp4") else "pillow"
    anim.save(out, writer=writer, fps=args.fps, dpi=args.dpi)
    plt.close(fig)
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ni", type=int, default=35)
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--length", type=float, default=120.0)
    p.add_argument("--re", type=float, default=0.9)
    p.add_argument("--method", choices=["cmd", "sicmd"], default="sicmd")
    p.add_argument("--adi", choices=["pr", "lod"], default="pr")
    p.add_argument("--solver", choices=cj.BACKENDS, default="dense")
    p.add_argument("--t-break", type=float, default=200.0)
    p.add_argument("--t-end", type=float, default=1700.0)
    p.add_argument("--frame-every", type=float, default=10.0, help="simulated time between frames")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--show-n", action="store_true", help="add a panel for the gate variable n")
    p.add_argument("--out", default="karma_spiral.mp4")
    args = p.parse_args()
    gx, gy, frames = simulate(args)
    render(args, gx, gy, frames)


if __name__ == "__main__":
    main()
