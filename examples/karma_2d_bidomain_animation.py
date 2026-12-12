"""Animate the generation of a spiral wave with the full bidomain model:
transmembrane voltage V on the left, extracellular potential phi_e on the right.

Broken-front protocol of ``karma_2d_spiral.py`` (2018 paper, Sec. 7.1): a
planar pulse travels in x; at t = t* the upper half of the domain is reset to
rest (V = n = 0) and the free end of the front curls into a spiral.  The
tissue uses Clerc (1976) conductivity ratios (unequal anisotropy), scaled so
that the monodomain-equivalent diffusivity along the fibres is the Karma
gamma, as in ``karma_2d_bidomain.py``.

The simulation runs on the JAX device in compiled chunks between frames; only
the frames are copied to the host.  The phi_e colour scale is symmetric and
fixed over the whole movie (its 99.5th percentile of |phi_e|).  Output format
follows the extension: ``.mp4`` (needs ffmpeg) or ``.gif`` (Pillow).

    python examples/karma_2d_bidomain_animation.py                     # 122x122, dt=0.25
    python examples/karma_2d_bidomain_animation.py --theta 30 --out spiral30.mp4
    python examples/karma_2d_bidomain_animation.py --scheme coupled --out spiral.gif
    python examples/karma_2d_bidomain_animation.py --disc --bath 2.0   # disc in a bath
"""
from __future__ import annotations

import argparse
import os
import time

import jax
import numpy as np

import cmdjax as cj
from cmdjax.anisotropic import cylinder_phase_field
from cmdjax.bidomain import Bidomain

CLERC = dict(il=1.74, it=0.193, el=6.25, et=2.36)  # mS/cm, Clerc (1976)


def sig2(z):
    return (0.5 * (1.0 - np.tanh(0.5 * z))) ** 2


def tensors(theta_deg, gamma):
    c = CLERC
    scale = gamma / (c["il"] * c["el"] / (c["il"] + c["el"]))
    th = np.deg2rad(theta_deg)
    f = np.array([np.cos(th), np.sin(th)])
    s = np.array([-np.sin(th), np.cos(th)])

    def t(a, b):
        return scale * (a * np.outer(f, f) + b * np.outer(s, s))

    return t(c["il"], c["it"]), t(c["el"], c["et"])


def simulate(args):
    model = cj.Karma(re=args.re)
    L = args.length
    gx = cj.Grid1D(0.0, L, args.ni, args.nc)
    gy = cj.Grid1D(0.0, L, args.ni, args.nc)
    si, se = tensors(args.theta, model.gamma)
    X, Y = np.meshgrid(gx.x_interior, gy.x_interior, indexing="ij")
    phi = cylinder_phase_field(X, Y, (L / 2, L / 2), 0.45 * L, 1.5) if args.disc else None
    sim = Bidomain([gx, gy], model, args.dt, si, se, phi=phi, sigma_bath=args.bath,
                   scheme=args.scheme, parabolic=args.parabolic)
    print(f"device={jax.devices()[0]}  grid={gx.np_}x{gy.np_}  scheme={args.scheme}"
          f"  parabolic={args.parabolic}  dt={args.dt}")

    x0 = 0.05 * L if not args.disc else 0.08 * L
    e0 = sig2(4 * (X - x0 - 5)) - sig2(4 * (X - x0 + 10))
    if phi is not None:
        e0 = e0 * (phi > 0.5)
    state = sim.initial_state(e0, 0.5)

    def grab(st):
        return np.asarray(sim.full(st[0])), np.asarray(sim.full(st[-1]))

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
            # reset V and the gates of the upper half; keep phi_e as warm start
            state = tuple(s.at[:, jcut:].set(0.0) for s in state[:-1]) + (state[-1],)
        if step % steps_frame == 0 or step == steps_total:
            frames.append((step * args.dt, *grab(state)))
            print(f"\r  t = {step * args.dt:8.1f} / {args.t_end:g}  ({len(frames)} frames)",
                  end="", flush=True)
    wall = time.perf_counter() - t0
    print(f"\n{steps_total} steps in {wall:.1f}s ({1e3 * wall / max(steps_total, 1):.2f} ms/step)")
    mask = None if phi is None else np.asarray(sim.full(sim.phi)) < 0.5
    return gx, gy, frames, mask


def render(args, gx, gy, frames, mask):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt

    out = args.out
    if out.endswith(".mp4") and not animation.writers.is_available("ffmpeg"):
        out = os.path.splitext(out)[0] + ".gif"
        print("ffmpeg not found; writing", out)

    ue_all = np.stack([f[2] for f in frames])
    lim = float(np.percentile(np.abs(ue_all if mask is None else ue_all[:, ~mask]), 99.5)) or 1.0

    def masked(a):
        return a if mask is None else np.ma.masked_where(mask, a)

    extent = [gx.a, gx.b, gy.a, gy.b]
    fig, (ax_v, ax_u) = plt.subplots(1, 2, figsize=(9.6, 4.4))
    _, v0, u0 = frames[0]
    im_v = ax_v.imshow(masked(v0).T, origin="lower", extent=extent, vmin=0, vmax=2.3,
                       cmap="viridis", interpolation="bilinear")
    im_u = ax_u.imshow(masked(u0).T, origin="lower", extent=extent, vmin=-lim, vmax=lim,
                       cmap="RdBu_r", interpolation="bilinear")
    ax_v.set_title("transmembrane voltage V")
    ax_u.set_title(r"extracellular potential $\phi_e$")
    fig.colorbar(im_v, ax=ax_v, shrink=0.8)
    fig.colorbar(im_u, ax=ax_u, shrink=0.8)
    contours = [None, None]

    def draw_contours(v):
        for c in contours:
            if c is not None:
                c.remove()
        # the V = 1 isoline (the front) on both panels
        contours[0] = ax_v.contour(gx.x, gy.x, v.T, levels=[1.0], colors="w", linewidths=0.8)
        contours[1] = ax_u.contour(gx.x, gy.x, v.T, levels=[1.0], colors="k", linewidths=0.5,
                                   alpha=0.6)

    draw_contours(v0)
    for ax in (ax_v, ax_u):
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
    title = fig.suptitle("")
    fig.tight_layout()

    def update(i):
        t, v, u = frames[i]
        im_v.set_data(masked(v).T)
        im_u.set_data(masked(u).T)
        draw_contours(v)
        phase = "planar pulse" if t < args.t_break else "broken front / spiral"
        title.set_text(f"Karma bidomain ({args.scheme})  {gx.np_}x{gy.np_}  dt={args.dt}"
                       f"   t = {t:7.1f}   [{phase}]")
        return [im_v, im_u, title]

    anim = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)
    writer = "ffmpeg" if out.endswith(".mp4") else "pillow"
    anim.save(out, writer=writer, fps=args.fps, dpi=args.dpi)
    plt.close(fig)
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--length", type=float, default=120.0)
    p.add_argument("--ni", type=int, default=60)
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.25)
    p.add_argument("--re", type=float, default=0.9)
    p.add_argument("--scheme", choices=["decoupled", "coupled"], default="decoupled")
    p.add_argument("--parabolic", choices=["implicit", "explicit"], default="implicit")
    p.add_argument("--theta", type=float, default=0.0, help="fibre angle (degrees)")
    p.add_argument("--disc", action="store_true", help="disc of tissue with a phase field")
    p.add_argument("--bath", type=float, default=None, help="bath conductivity (with --disc)")
    p.add_argument("--t-break", type=float, default=200.0)
    p.add_argument("--t-end", type=float, default=1500.0)
    p.add_argument("--frame-every", type=float, default=10.0, help="simulated time between frames")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--out", default="karma_bidomain_spiral.mp4")
    args = p.parse_args()
    render(args, *simulate(args))


if __name__ == "__main__":
    main()
