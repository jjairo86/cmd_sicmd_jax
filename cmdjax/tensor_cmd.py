"""3-D CMD with a full, spatially varying diffusion tensor and a phase field.

Solves

    E_t = (1/phi) div(phi D(x) grad E) + f(E, n)/tau_E,

where D(x) is a symmetric 3x3 tensor field (e.g. from rule-based fibres,
:mod:`cmdjax.fibres`, or DTI) and phi the phase field of the tissue
(:mod:`cmdjax.nifti`).  This generalises :class:`~cmdjax.anisotropic.AnisotropicCMD`,
whose tensor only depends on z and has D_xz = D_yz = 0.

The operator is evaluated in conservative (flux) form,

    q_i = phi * sum_j D_ij dE/dx_j,      div = sum_i dq_i/dx_i,

with every derivative a windowed Chebyshev-multidomain D1 product (6 per
evaluation, no derivatives of D needed).  The gradient of E uses the usual
no-flux end values (:meth:`Grid1D.ops_d1`).  The divergence is taken with
the flux set to zero at the two ends of each line, which is the no-flux
condition on the box faces; with the tissue embedded in the box the phase
field already makes the flux vanish there.

Time stepping is explicit Euler (CMD).  Use :meth:`TensorCMD.max_stable_dt`
to estimate the stability limit of the diffusion part.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .integrators import Simulation

#: Order of the 6 independent components used throughout cmdjax.
TENSOR_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
_IJ = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3,
       (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}


def _d1_zero_ends(grid, dtype):
    """First derivative at the interior points of interior data whose two end
    values are zero (used for the divergence of the flux)."""
    win = jnp.asarray(grid.windows.reshape(-1))
    d1i_t = jnp.asarray(grid.d1[1:-1].T, dtype=dtype)
    ni, nc = grid.ni, grid.nc

    def apply(v, axis):
        v = jnp.moveaxis(v, axis, -1)
        pad = [(0, 0)] * (v.ndim - 1) + [(1, 1)]
        full = jnp.pad(v, pad)
        w = jnp.take(full, win, axis=-1).reshape(full.shape[:-1] + (ni, nc))
        out = (w @ d1i_t).reshape(v.shape)
        return jnp.moveaxis(out, -1, axis)

    return apply


def as_components(d, shape):
    """Return the tensor as a (6, *shape) array in :data:`TENSOR_COMPONENTS`
    order.  ``d`` may be (6, ...), (3, 3, ...) or a scalar (isotropic)."""
    d = np.asarray(d, dtype=float)
    if d.ndim == 0:
        out = np.zeros((6,) + tuple(shape))
        out[:3] = d
        return out
    if d.shape[:2] == (3, 3):
        d = np.stack([d[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))])
    if d.shape[0] != 6:
        raise ValueError("diffusion tensor must have shape (6, ...) or (3, 3, ...)")
    return np.broadcast_to(d, (6,) + tuple(shape)).copy()


class TensorCMD(Simulation):
    """Explicit CMD for (1/phi) div(phi D(x) grad E) + reaction.

    Parameters
    ----------
    grids : three :class:`~cmdjax.multidomain.Grid1D` (x, y, z).
    model : reaction model (``model.diffusion`` is ignored).
    dt : time step.
    d : diffusion tensor on the interior grid: (6, *shape) in the order
        xx, yy, zz, xy, xz, yz, or (3, 3, *shape), or anything broadcastable
        to it (a constant tensor, or a scalar for isotropic diffusion).
    phi : phase field on the interior grid, or None for phi = 1.
    phi_min : points with phi < phi_min are frozen (0.005 as in the paper).
    """

    def __init__(self, grids, model, dt, d, phi=None, phi_min=0.005, dtype=None):
        if len(grids) != 3:
            raise ValueError("TensorCMD needs three grids (x, y, z)")
        super().__init__(grids, model, dt, method="cmd", dtype=dtype)
        self._d1 = [g.ops_d1(self.dtype) for g in self.grids]
        self._d1z = [_d1_zero_ends(g, self.dtype) for g in self.grids]
        self.d = jnp.asarray(as_components(d, self.shape), self.dtype)
        if phi is None:
            phi = np.ones(self.shape)
        phi = jnp.asarray(np.broadcast_to(phi, self.shape), self.dtype)
        self.phi = phi
        self.mask = (phi >= phi_min).astype(self.dtype)
        self.inv_phi = self.mask / jnp.maximum(phi, phi_min)
        # phi * D, precomputed
        self._pd = self.d * phi[None]

    def diffusion_term(self, e):
        """(1/phi) div(phi D grad E) at the interior points."""
        g = [d1(e, ax) for ax, d1 in enumerate(self._d1)]
        pd = self._pd
        div = 0.0
        for i in range(3):
            qi = sum(pd[_IJ[i, j]] * g[j] for j in range(3))
            div = div + self._d1z[i](qi, i)
        return div * self.inv_phi

    def _step(self, state):
        dt = self.dt
        rates = self.model.reaction(state)
        e = state[0]
        e_new = e + dt * self.mask * (self.diffusion_term(e) + rates[0])
        gates = tuple(s + dt * self.mask * r for s, r in zip(state[1:], rates[1:]))
        return (e_new,) + gates

    def max_stable_dt(self, n_iter=60, seed=0, safety=0.9):
        """Estimate the explicit-Euler limit dt < 2/|lambda_max| of the
        diffusion operator by power iteration (masked points excluded).

        The operator is not exactly symmetric, so this is an estimate; the
        returned value already includes ``safety``.  The reaction may need a
        smaller dt still."""
        op = jax.jit(lambda v: self.mask * self.diffusion_term(v))
        v = jnp.asarray(np.random.default_rng(seed).standard_normal(self.shape),
                        self.dtype) * self.mask
        lam = 0.0
        for _ in range(n_iter):
            w = op(v)
            nrm = float(jnp.linalg.norm(w))
            if nrm == 0.0:
                return np.inf
            lam = nrm / float(jnp.linalg.norm(v))
            v = w / nrm
        return safety * 2.0 / lam
