"""1-D convergence study for CMD and SICMD (thesis Sec. 4.3, Tables 4.3-4.10).

A propagating pulse from the initial condition (4.12) (Karma) or (4.13)
(minimal ventricular) is integrated to time T.  The error of each
configuration is eq. (4.10): the max over sampled times of the max-norm
difference to a fine CMD reference, evaluated by Chebyshev interpolation of
the reference at the coarse nodes.

    python examples/karma_1d.py                       # Karma, quick
    python examples/karma_1d.py --model mv            # minimal ventricular
    python examples/karma_1d.py --plot pulse.png      # also plot final profile

Defaults are sized to run in about a minute on a laptop CPU; raise
--ref-ni / lower --ref-dt for thesis-quality references on a GPU.
"""
from __future__ import annotations

import argparse
import time

import jax.numpy as jnp
import numpy as np

import cmdjax as cj


def sig2(z):
    """1 / (1 + exp(z))**2 without overflow."""
    return (0.5 * (1.0 - np.tanh(0.5 * z))) ** 2


def setup(model_name):
    if model_name == "karma":
        model = cj.Karma()
        a, b, t_end = 0.0, 120.0, 250.0

        def ic(x):
            e = sig2(4 * (x - 5)) - sig2(4 * (x + 10))
            return (e, np.full_like(x, 0.5))
    else:
        model = cj.MinimalVentricular()
        a, b, t_end = 0.0, 200.0, 100.0

        def ic(x):
            u = sig2(4 * (x - 10)) - sig2(4 * (x - 5))
            return (u, np.ones_like(x), np.ones_like(x), np.zeros_like(x))
    return model, a, b, t_end, ic


def solve(model, a, b, ic, method, ni, nc, dt, t_end, every, solver):
    g = cj.Grid1D(a, b, ni, nc)
    sim = cj.Simulation(g, model, dt, method=method, solver=solver)
    state = tuple(jnp.asarray(v) for v in ic(g.x_interior))
    t0 = time.perf_counter()
    state, snaps = sim.run(state, t_end, save_every=every)
    state[0].block_until_ready()
    wall = time.perf_counter() - t0
    volt = [np.asarray(sim.full(s[0])) for _, s in snaps]
    return g, volt, wall, state


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["karma", "mv"], default="karma")
    p.add_argument("--t-end", type=float, default=None)
    p.add_argument("--every", type=float, default=10.0, help="sampling interval for eq. (4.10)")
    p.add_argument("--ref-ni", type=int, default=150)
    p.add_argument("--ref-nc", type=int, default=8)
    p.add_argument("--ref-dt", type=float, default=1e-4)
    p.add_argument("--nc", type=int, nargs="+", default=[4, 8])
    p.add_argument("--np", type=int, nargs="+", default=[150, 300, 500])
    p.add_argument("--dts", type=float, nargs="+", default=[1e-2, 1e-3])
    p.add_argument("--solver", default="dense", choices=cj.BACKENDS)
    p.add_argument("--plot", default=None, help="save final profiles to this PNG")
    args = p.parse_args()

    model, a, b, t_end, ic = setup(args.model)
    t_end = args.t_end or t_end

    print(f"model={args.model} domain=[{a},{b}] T={t_end}")
    print(f"reference: CMD ni={args.ref_ni} nc={args.ref_nc} dt={args.ref_dt} ...", flush=True)
    gref, vref, wall, _ = solve(model, a, b, ic, "cmd", args.ref_ni, args.ref_nc,
                                args.ref_dt, t_end, args.every, args.solver)
    print(f"  Np={gref.np_}, {wall:.1f}s")

    rows = []
    for method in ("cmd", "sicmd"):
        for nc in args.nc:
            for npts in args.np:
                ni = max(1, round((npts - 2) / (nc - 2)))
                for dt in args.dts:
                    g, v, wall, state = solve(model, a, b, ic, method, ni, nc, dt, t_end,
                                              args.every, args.solver)
                    if not all(np.isfinite(vi).all() for vi in v):
                        err = np.inf
                    else:
                        err = max(np.abs(vi - gref.interpolate(vr, g.x)).max()
                                  for vi, vr in zip(v, vref))
                    rows.append((method, g.np_, ni, nc, dt, err, wall))
                    tag = "unstable" if not np.isfinite(err) else f"{err:.3e}"
                    print(f"{method:6s} Np={g.np_:5d} ({ni:4d},{nc:2d}) dt={dt:.0e}  "
                          f"err={tag:>10s}  {wall:6.2f}s", flush=True)

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g, _, _, state = solve(model, a, b, ic, "sicmd", 249, 4, 1e-2, t_end, None, args.solver)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for name, var in zip(model.names, state):
            full = np.asarray(cj.extend_all(var, [g])) if name == model.names[0] else \
                np.concatenate([[var[0]], np.asarray(var), [var[-1]]])
            ax.plot(g.x, full, label=f"{name}(x, {t_end:g})")
        ax.set_xlabel("x")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=130)
        print("saved", args.plot)


if __name__ == "__main__":
    main()
