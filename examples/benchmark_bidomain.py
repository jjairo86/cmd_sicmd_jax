"""Per-step cost and GMRES iteration counts of the bidomain schemes.

Karma kinetics on [0, 120]^2 (or a disc of tissue in it), Clerc conductivity
ratios with fibres at 17 degrees, a propagating front as the state.  Prints
ms/step (after compilation) and the GMRES iterations of one solve of each
system with each preconditioner.

    python examples/benchmark_bidomain.py --ni 60 --nc 4
"""
from __future__ import annotations

import argparse
import time

import jax
import numpy as np

import cmdjax as cj
from cmdjax.anisotropic import cylinder_phase_field
from cmdjax.bidomain import Bidomain


def tensors(theta, gamma=1.171):
    """Clerc (1976) conductivities, scaled so that the monodomain-equivalent
    diffusivity along the fibres is the Karma gamma."""
    il, it, el, et = 1.74, 0.193, 6.25, 2.36
    scale = gamma / (il * el / (il + el))
    f = np.array([np.cos(theta), np.sin(theta)])
    s = np.array([-np.sin(theta), np.cos(theta)])
    t = lambda a, b: scale * (a * np.outer(f, f) + b * np.outer(s, s))  # noqa: E731
    return t(il, it), t(el, et)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ni", type=int, default=60)
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--dt", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--iters", action="store_true", help="also count GMRES iterations")
    args = p.parse_args()
    L = 120.0
    gs = [cj.Grid1D(0.0, L, args.ni, args.nc), cj.Grid1D(0.0, L, args.ni, args.nc)]
    X, Y = np.meshgrid(gs[0].x_interior, gs[1].x_interior, indexing="ij")
    si, se = tensors(np.deg2rad(17.0))
    disc = cylinder_phase_field(X, Y, (L / 2, L / 2), 0.45 * L, 1.5)
    cases = [("box", None, None), ("disc+bath", disc, 2.0), ("disc insulated", disc, None)]
    model = cj.Karma(re=0.9)
    print(f"device={jax.devices()[0]}  grid={gs[0].np_}^2  dt={args.dt}")
    for name, phi, bath in cases:
        e0 = 2.0 * np.exp(-((X - 0.3 * L) ** 2 + (Y - 0.5 * L) ** 2) / 30.0)
        for scheme, par in (("decoupled", "explicit"), ("decoupled", "implicit"), ("coupled", "implicit")):
            dt = args.dt
            sim = Bidomain(gs, model, dt, si, se, phi=phi, sigma_bath=bath, scheme=scheme, parabolic=par)
            if par == "explicit":
                dt = min(dt, sim.max_stable_dt())
                sim = Bidomain(gs, model, dt, si, se, phi=phi, sigma_bath=bath, scheme=scheme,
                               parabolic=par)
            st = sim.initial_state(e0, 0.0)
            st, _ = sim.run(st, 20.0)  # develop a front, compile
            jax.block_until_ready(sim.advance(st, args.steps))
            t0 = time.perf_counter()
            jax.block_until_ready(sim.advance(st, args.steps))
            ms = 1e3 * (time.perf_counter() - t0) / args.steps
            line = f"{name:15s} {scheme:9s} {par:8s} dt={dt:.3g}  {ms:8.2f} ms/step"
            if args.iters:
                which = "coupled" if scheme == "coupled" else "elliptic"
                its = {pc: sim.krylov_iterations(st[0], which, precond=pc)
                       for pc in ("fdm", "scaled")}
                line += f"  GMRES its ({which}) {its}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
