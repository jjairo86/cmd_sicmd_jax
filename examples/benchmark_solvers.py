"""Time one 2-D SICMD (ADI) step of the Karma model for every solver back-end,
plus the explicit CMD step, over a range of grid sizes.

    python examples/benchmark_solvers.py
    python examples/benchmark_solvers.py --np 152 302 602 1202 --nc 8 --steps 200
    CMDJAX_X64=0 python examples/benchmark_solvers.py   # float32

Run it on the GPU machine: ``jax.devices()`` decides where it runs.
"""
from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import cmdjax as cj


def time_sim(sim, steps, repeats=3):
    st = (jnp.full(sim.shape, 0.1), jnp.full(sim.shape, 0.5))
    sim.advance(st, steps)[0].block_until_ready()  # compile + warm-up
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        sim.advance(st, steps)[0].block_until_ready()
        best = min(best, time.perf_counter() - t0)
    return best / steps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--np", type=int, nargs="+", default=[152, 302, 602])
    p.add_argument("--nc", type=int, default=8)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--adi", choices=["pr", "lod"], default="pr")
    p.add_argument("--backends", nargs="+", default=list(cj.BACKENDS))
    p.add_argument("--spsolve-max-np", type=int, default=302,
                   help="skip spsolve above this size (it refactorises every call)")
    args = p.parse_args()

    dev = jax.devices()[0]
    print(f"device: {dev}  dtype: {jnp.result_type(float)}  adi: {args.adi}  nc: {args.nc}")
    model = cj.Karma()
    cols = ["cmd"] + args.backends
    print(f"{'Np x Np':>12s}" + "".join(f"{c:>12s}" for c in cols) + "   (ms / step)")
    for npts in args.np:
        ni = max(1, round((npts - 2) / (args.nc - 2)))
        g = cj.Grid1D(0.0, 120.0, ni, args.nc)
        line = f"{g.np_:>5d} x {g.np_:<5d}"
        for c in cols:
            if c == "spsolve" and g.np_ > args.spsolve_max_np:
                line += f"{'skip':>12s}"
                continue
            try:
                if c == "cmd":
                    sim = cj.Simulation([g, g], model, min(args.dt, 1e-3), method="cmd")
                else:
                    sim = cj.Simulation([g, g], model, args.dt, method="sicmd", solver=c, adi=args.adi)
                line += f"{1e3 * time_sim(sim, args.steps):12.3f}"
            except Exception as exc:  # report and continue with the others
                line += f"{'err':>12s}"
                print(f"  {c}: {type(exc).__name__}: {exc}")
        print(line, flush=True)
    print("Note: CMD needs a much smaller dt for stability (thesis Fig. 4.4), so compare "
          "cost per unit of simulated time, not per step.")


if __name__ == "__main__":
    main()
