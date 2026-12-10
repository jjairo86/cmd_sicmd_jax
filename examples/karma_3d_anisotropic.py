"""Karma model in a cylindrical slab with rotational fibre anisotropy, solved
with CMD and a phase field (Rodriguez-Padilla & Olmos-Liceaga, IJMSSC 2018,
Sec. 4).

Paper set-up (the defaults): box [0,250] x [0,250] x [0,50], a cylinder of
radius 100 centred in the box, fibres rotating linearly by 120 degrees from
-60 (bottom) to +60 (top), Karma parameter set 1 (tau_E = 5, tau_n = 250,
E_h = 3, M = 3, Re = 0.8), IC E = 3 for x <= 50 and n = 0.5,
Ni = 40 x 40 x 14 subdomains with Nc = 4 (82 x 82 x 30 points), dt = 0.01.

The paper does not list the diffusivities; the defaults are D_par = 1.171
(gamma), and D_perp = D_trans = D_par / 4.  ``--t-break`` optionally resets
half of the tissue to rest, as in the 2-D protocol, to start a scroll wave.

    python examples/karma_3d_anisotropic.py --t-end 100           # quick look
    python examples/karma_3d_anisotropic.py                       # paper: T = 500
    python examples/karma_3d_anisotropic.py --set 2               # Re=0.9, M=7

Output: E = 1.2 level curves on the bottom, middle and top planes at the
snapshot times (like Fig. 3 of the paper) plus the E field on the middle plane.
"""
from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import cmdjax as cj
from cmdjax.anisotropic import AnisotropicCMD, cylinder_phase_field

SETS = {1: dict(re=0.8, m=3.0), 2: dict(re=0.9, m=7.0)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ni", type=int, default=40)
    p.add_argument("--niz", type=int, default=14)
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--t-end", type=float, default=500.0)
    p.add_argument("--snapshots", type=float, nargs="+", default=None,
                   help="times to plot (default: T/5, 3T/5, T)")
    p.add_argument("--set", type=int, choices=[1, 2], default=1)
    p.add_argument("--d-par", type=float, default=1.171)
    p.add_argument("--d-perp", type=float, default=None, help="default d_par/4")
    p.add_argument("--d-trans", type=float, default=None, help="default d_par/4")
    p.add_argument("--dtheta", type=float, default=120.0, help="total fibre rotation (deg)")
    p.add_argument("--radius", type=float, default=100.0)
    p.add_argument("--width", type=float, default=None,
                   help="phase-field interface width (default 2 mean grid spacings)")
    p.add_argument("--t-break", type=float, default=None)
    p.add_argument("--out", default="karma_3d_anisotropic.png")
    args = p.parse_args()

    lx = ly = 250.0
    lz = 50.0
    model = cj.Karma(tau_e=5.0, tau_n=250.0, gamma=args.d_par, e_h=3.0, e_n=1.0,
                     e_star=1.5414, sigmoid_k=None, **SETS[args.set])
    gx = cj.Grid1D(0.0, lx, args.ni, args.nc)
    gy = cj.Grid1D(0.0, ly, args.ni, args.nc)
    gz = cj.Grid1D(0.0, lz, args.niz, args.nc)
    width = args.width or 2.0 * lx / gx.np_
    X, Y, Z = np.meshgrid(gx.x_interior, gy.x_interior, gz.x_interior, indexing="ij")
    phi = cylinder_phase_field(X, Y, (lx / 2, ly / 2), args.radius, width)
    d_perp = args.d_perp if args.d_perp is not None else args.d_par / 4
    d_trans = args.d_trans if args.d_trans is not None else args.d_par / 4
    sim = AnisotropicCMD([gx, gy, gz], model, args.dt, args.d_par, d_perp, d_trans,
                         delta_theta_deg=args.dtheta, phi=phi)
    print(f"device={jax.devices()[0]}  grid={gx.np_}x{gy.np_}x{gz.np_}  dt={args.dt}  "
          f"D=({args.d_par}, {d_perp}, {d_trans})  dtheta={args.dtheta}  set={args.set}")

    mask = np.asarray(sim.mask) > 0
    e0 = np.where((X <= 50.0) & mask, 3.0, 0.0)
    state = (jnp.asarray(e0), jnp.asarray(np.where(mask, 0.5, 0.0)))

    snaps = sorted(args.snapshots or [args.t_end / 5, 3 * args.t_end / 5, args.t_end])
    events = sorted(set(snaps + ([args.t_break] if args.t_break else [])))
    frames, t_now = [], 0.0
    t0 = time.perf_counter()
    for t in events:
        state, _ = sim.run(state, t - t_now)
        t_now = t
        if args.t_break is not None and np.isclose(t, args.t_break):
            rest = jnp.asarray(Y >= ly / 2)
            state = tuple(jnp.where(rest, 0.0, s) for s in state)
        if any(np.isclose(t, s) for s in snaps):
            frames.append((t, np.asarray(state[0])))
            print(f"  t = {t:g}", flush=True)
    wall = time.perf_counter() - t0
    steps = int(round(t_now / args.dt))
    print(f"{steps} steps in {wall:.1f}s ({1e3 * wall / steps:.3f} ms/step, incl. compile)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xi, yi, zi = gx.x_interior, gy.x_interior, gz.x_interior
    planes = [(0, "bottom"), (len(zi) // 2, "middle"), (len(zi) - 1, "top")]
    fig, axs = plt.subplots(len(planes), len(frames) + 1,
                            figsize=(3.3 * (len(frames) + 1), 3.2 * len(planes)), squeeze=False)
    for r, (k, name) in enumerate(planes):
        for c, (t, e) in enumerate(frames):
            ax = axs[r, c]
            ax.contour(xi, yi, phi[:, :, k].T, levels=[0.5], colors="0.6", linewidths=0.8)
            ax.contour(xi, yi, e[:, :, k].T, levels=[1.2], colors="k", linewidths=1.0)
            ax.set_title(f"{name} z={zi[k]:.1f}, t={t:g}", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        ax = axs[r, -1]
        im = ax.pcolormesh(xi, yi, frames[-1][1][:, :, k].T, vmin=0, vmax=3, shading="auto")
        ax.set_title(f"E, {name}, t={frames[-1][0]:g}", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axs[:, -1], shrink=0.6)
    fig.suptitle("Karma, rotational anisotropy + phase field (CMD), E = 1.2 level curves")
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
