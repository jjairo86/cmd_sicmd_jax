"""CMD and SICMD time integrators on tensor-product multidomain grids.

State: a tuple of arrays (voltage first), each of shape
``(g.n for g in grids)``, i.e. *interior* values only; the no-flux end values
are implied (see :mod:`cmdjax.multidomain`).

CMD   (explicit Euler, eq. 4.5):
    V^{n+1} = V^n + dt * (D * sum_axes D2hat_axis V^n + R_V(V^n))

SICMD (diffusion implicit, reaction explicit, eq. 4.7), 1-D:
    (I - dt D D2hat) V^{n+1} = V^n + dt R_V(V^n)

SICMD in 2-D/3-D uses ADI on the diffusion with the reaction explicit:

``adi="pr"``  Peaceman-Rachford (2-D only), second order in the splitting:
    (I - dt/2 D Dx) V*      = (I + dt/2 D Dy) V^n + dt/2 R_V(V^n)
    (I - dt/2 D Dy) V^{n+1} = (I + dt/2 D Dx) V*  + dt/2 R_V(V^n)
``adi="lod"`` Locally one-dimensional (Yanenko) splitting, any dimension,
    first order and unconditionally stable, the direct extension of (4.7):
    (I - dt D Dx) V* = V^n + dt R_V(V^n);  (I - dt D Dy) V** = V*;  ...

Gating variables are always advanced with explicit Euler.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from .multidomain import Grid1D, extend_all
from .solvers import make_solver


class Simulation:
    def __init__(self, grids, model, dt, method="sicmd", solver="dense", adi="pr", dtype=None):
        if isinstance(grids, Grid1D):
            grids = [grids]
        self.grids = list(grids)
        self.model = model
        self.dt = float(dt)
        self.method = method.lower()
        self.adi = adi.lower()
        self.solver_name = solver
        self.dtype = dtype or jnp.result_type(float)
        self.shape = tuple(g.n for g in self.grids)
        ndim = len(self.grids)
        if self.method not in ("cmd", "sicmd"):
            raise ValueError("method must be 'cmd' or 'sicmd'")
        if self.method == "sicmd" and ndim > 1 and self.adi == "pr" and ndim != 2:
            raise ValueError("Peaceman-Rachford ADI is 2-D only; use adi='lod'")

        self._d2 = [g.ops(self.dtype)[1] for g in self.grids]
        dcoef = model.diffusion
        self._solves = []
        if self.method == "sicmd":
            c = self.dt * dcoef
            if ndim == 2 and self.adi == "pr":
                c = 0.5 * c
            for g, d2 in zip(self.grids, self._d2):
                a = sp.identity(g.n, format="csr") - c * g.d2hat()

                def matvec(v, axis, d2=d2, c=c):
                    return v - c * d2(v, axis)

                self._solves.append(make_solver(a, solver, bandwidth=g.bandwidth,
                                                matvec=matvec, dtype=self.dtype))
        self.step = jax.jit(self._step)

    # ----------------------------------------------------------- one step
    def laplacian(self, v):
        return sum(d2(v, ax) for ax, d2 in enumerate(self._d2))

    def _step(self, state):
        dt, dcoef = self.dt, self.model.diffusion
        rates = self.model.reaction(state)
        v = state[0]
        if self.method == "cmd":
            v_new = v + dt * (dcoef * self.laplacian(v) + rates[0])
        elif len(self.grids) == 1:
            v_new = self._solves[0](v + dt * rates[0], 0)
        elif self.adi == "pr":
            h = 0.5 * dt
            sx, sy = self._solves
            d2x, d2y = self._d2
            vs = sx(v + h * dcoef * d2y(v, 1) + h * rates[0], 0)
            v_new = sy(vs + h * dcoef * d2x(vs, 0) + h * rates[0], 1)
        else:  # lod
            v_new = v + dt * rates[0]
            for ax, s in enumerate(self._solves):
                v_new = s(v_new, ax)
        gates = tuple(s + dt * r for s, r in zip(state[1:], rates[1:]))
        return (v_new,) + gates

    # ------------------------------------------------------------- driving
    @partial(jax.jit, static_argnums=(0, 2))
    def advance(self, state, n_steps):
        """Take ``n_steps`` steps inside one compiled loop."""
        return jax.lax.fori_loop(0, n_steps, lambda i, s: self._step(s), state)

    def run(self, state, t_end, save_every=None):
        """Integrate to ``t_end``; returns final state and, if ``save_every``
        (a time interval) is given, a list of (t, state) snapshots."""
        n_total = int(round(t_end / self.dt))
        if save_every is None:
            return self.advance(state, n_total), []
        chunk = max(1, int(round(save_every / self.dt)))
        snaps, done = [(0.0, state)], 0
        while done < n_total:
            k = min(chunk, n_total - done)
            state = self.advance(state, k)
            done += k
            snaps.append((done * self.dt, state))
        return state, snaps

    # ------------------------------------------------------------- helpers
    def interior(self, full):
        """Restrict a full-grid array (boundary included) to the unknowns."""
        full = jnp.asarray(full, self.dtype)
        return full[tuple(slice(1, -1) for _ in self.grids)]

    def full(self, v):
        """Rebuild the boundary-inclusive array from interior unknowns."""
        return extend_all(v, self.grids, self.dtype)

    def coords(self, interior=True):
        xs = [g.x_interior if interior else g.x for g in self.grids]
        return np.meshgrid(*xs, indexing="ij") if len(xs) > 1 else xs[0]
