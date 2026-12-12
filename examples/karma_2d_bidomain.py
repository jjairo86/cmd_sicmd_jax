"""2-D spiral wave in the Karma model with the full bidomain equations.

Same broken-front protocol as ``karma_2d_spiral.py`` (Rodriguez-Padilla &
Olmos-Liceaga 2018, Sec. 7.1), on [0, L]^2 with straight fibres at angle
``--theta`` and *unequal* anisotropy ratios, so the bidomain solution differs
from any monodomain one.  The default conductivities are the Clerc (1976)
ratios, scaled so that the equivalent monodomain diffusivity along the
fibres is the Karma value gamma = 1.171:

    sigma_il : sigma_it : sigma_el : sigma_et = 1.74 : 0.193 : 6.25 : 2.36 (mS/cm)

``--disc`` embeds a disc of tissue in the box with a phase field (insulated
by default, ``--bath S`` immerses it in a bath of conductivity S).  It also
runs ``--compare-mono`` a monodomain simulation with the harmonic-mean
tensor s_i s_e / (s_i + s_e) along each fibre axis for comparison.

    python examples/karma_2d_bidomain.py                      # box, decoupled SICMD
    python examples/karma_2d_bidomain.py --scheme coupled
    python examples/karma_2d_bidomain.py --parabolic explicit --dt 0.02
    python examples/karma_2d_bidomain.py --disc --bath 2.0 --t-end 800
"""
from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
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

    si, se = t(c["il"], c["it"]), t(c["el"], c["et"])
    hm = lambda a, b: a * b / (a + b)  # noqa: E731
    sm = t(hm(c["il"], c["el"]), hm(c["it"], c["et"]))
    return si, se, sm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--length", type=float, default=120.0)
    p.add_argument("--ni", type=int, default=60)
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.25)
    p.add_argument("--scheme", choices=["decoupled", "coupled"], default="decoupled")
    p.add_argument("--parabolic", choices=["implicit", "explicit"], default="implicit")
    p.add_argument("--precond", choices=["scaled", "fdm", "none"], default=None)
    p.add_argument("--theta", type=float, default=0.0, help="fibre angle (degrees)")
    p.add_argument("--disc", action="store_true", help="disc of tissue with a phase field")
    p.add_argument("--bath", type=float, default=None, help="bath conductivity (with --disc)")
    p.add_argument("--compare-mono", action="store_true")
    p.add_argument("--t-break", type=float, default=200.0)
    p.add_argument("--t-end", type=float, default=1200.0)
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--out", default="karma_bidomain.png")
    args = p.parse_args()

    model = cj.Karma(re=0.9)
    L = args.length
    gx = cj.Grid1D(0.0, L, args.ni, args.nc)
    gy = cj.Grid1D(0.0, L, args.ni, args.nc)
    si, se, sm = tensors(args.theta, model.gamma)
    X, Y = np.meshgrid(gx.x_interior, gy.x_interior, indexing="ij")
    phi = cylinder_phase_field(X, Y, (L / 2, L / 2), 0.45 * L, 1.5) if args.disc else None
    sim = Bidomain([gx, gy], model, args.dt, si, se, phi=phi, sigma_bath=args.bath,
                   scheme=args.scheme, parabolic=args.parabolic, precond=args.precond)
    print(f"device={jax.devices()[0]}  grid={gx.np_}x{gy.np_}  scheme={args.scheme}"
          f"  parabolic={args.parabolic}  dt={args.dt}  explicit limit ~{sim.max_stable_dt():.3g}")

    x0 = 0.05 * L if not args.disc else 0.08 * L
    e0 = sig2(4 * (X - x0 - 5)) - sig2(4 * (X - x0 + 10))
    if phi is not None:
        e0 = e0 * (phi > 0.5)
    state = sim.initial_state(e0, 0.5)
    mono = None
    if args.compare_mono:
        # equal anisotropy (s_e = s_i = 2 s_m) reduces exactly to monodomain s_m
        mono = Bidomain([gx, gy], model, args.dt, 2 * sm, 2 * sm, phi=phi, sigma_bath=args.bath)
        mstate = mono.initial_state(e0, 0.5)

    def brk(st):
        jcut = gy.np_ // 2 - 1
        out = [s.at[:, jcut:].set(0.0) for s in st[:-1]]
        return tuple(out) + (st[-1],)

    t0 = time.perf_counter()
    state, _ = sim.run(state, args.t_break)
    state = brk(state)
    if mono is not None:
        mstate, _ = mono.run(mstate, args.t_break)
        mstate = brk(mstate)
    times = np.linspace(args.t_break, args.t_end, args.frames + 1)[1:]
    frames, t_now = [], args.t_break
    for t in times:
        state, _ = sim.run(state, t - t_now)
        row = [np.asarray(sim.full(state[0])), np.asarray(sim.full(state[-1]))]
        if mono is not None:
            mstate, _ = mono.run(mstate, t - t_now)
            row.append(np.asarray(mono.full(mstate[0])))
        t_now = t
        frames.append((t, row))
    jax.block_until_ready(state)
    wall = time.perf_counter() - t0
    steps = int(round(args.t_end / args.dt))
    print(f"{steps} steps in {wall:.1f}s ({1e3 * wall / steps:.2f} ms/step, incl. compile)")
    print(f"elliptic residual (last step, up to a constant): "
          f"{sim.elliptic_residual(state[0], sim.solve_elliptic(state[0], state[-1])):.1e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Xf, Yf = np.meshgrid(gx.x, gy.x, indexing="ij")
    ncol = 3 if mono is not None else 2
    titles = ["V (bidomain)", "phi_e", "V (monodomain)"][:ncol]
    fig, axs = plt.subplots(len(frames), ncol, figsize=(3.3 * ncol, 3.0 * len(frames)), squeeze=False)
    for r, (t, row) in enumerate(frames):
        for c, fld in enumerate(row):
            ax = axs[r, c]
            if c == 1:
                lim = np.abs(fld).max()
                im = ax.pcolormesh(Xf, Yf, fld, shading="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
            else:
                im = ax.pcolormesh(Xf, Yf, fld, shading="auto", vmin=0, vmax=2.3, cmap="viridis")
                ax.contour(Xf, Yf, fld, levels=[1.0], colors="w", linewidths=0.7)
            ax.set_title(f"{titles[c]}, t = {t:g}", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(f"Karma bidomain, {args.scheme}/{args.parabolic}, {gx.np_}x{gy.np_}, dt={args.dt}")
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
