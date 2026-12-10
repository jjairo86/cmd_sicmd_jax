"""Overlapping Chebyshev multidomain grid in one dimension (Olmos & Shizgal 2006).

Layout (thesis Sec. 4.2.1, Rodriguez-Padilla & Olmos-Liceaga 2018 Sec. 3):

* ``[a, b]`` is covered by ``ni`` subintervals of equal length ``ell``, each
  carrying ``nc`` Chebyshev-Lobatto points.
* Neighbouring subintervals overlap in exactly two points:
  ``x^{mu+1}_0 = x^mu_{nc-2}`` and ``x^{mu+1}_1 = x^mu_{nc-1}``.
  (By the symmetry of the Lobatto points the first and last gaps are equal,
  so this is consistent.)
* Total number of points ``np_ = (nc - 2) * ni + 2``; global indices
  ``0 .. np_-1``.  Window ``mu`` covers global points
  ``mu*(nc-2) .. mu*(nc-2)+nc-1``.
* Each window evaluates the second derivative only at its ``nc-2`` interior
  points, so the windows' interiors partition the global interior points
  ``1 .. np_-2``.  The two global end values are given by the homogeneous
  Neumann (no-flux) condition written with the first-derivative rows,
  eq. (4.6).  Eliminating them gives the reduced operator ``D2hat`` of size
  ``(np_-2) x (np_-2)`` used by SICMD (eq. 4.7).  It is banded with
  half-bandwidth ``nc-2``.

The unknowns carried in time by every integrator are the *interior* values;
:meth:`Grid1D.extend` rebuilds the end points when needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from .chebyshev import diff_matrices, lobatto_points


@dataclass
class Grid1D:
    a: float
    b: float
    ni: int
    nc: int
    # derived (filled in __post_init__)
    np_: int = field(init=False)
    ell: float = field(init=False)
    x: np.ndarray = field(init=False, repr=False)
    windows: np.ndarray = field(init=False, repr=False)
    d1: np.ndarray = field(init=False, repr=False)  # physical, (nc, nc)
    d2: np.ndarray = field(init=False, repr=False)  # physical, (nc, nc)
    bc: np.ndarray = field(init=False, repr=False)  # (2, n) end values = bc @ interior

    def __post_init__(self):
        ni, nc = self.ni, self.nc
        if nc < 4:
            raise ValueError("nc must be >= 4 (two-point overlap needs >= 2 interior points)")
        if ni < 1:
            raise ValueError("ni must be >= 1")
        z = lobatto_points(nc)
        # shift between consecutive windows in units of ell: (z_{nc-2}+1)/2
        s = 0.5 * (z[nc - 2] + 1.0)
        length = self.b - self.a
        self.ell = length / ((ni - 1) * s + 1.0)
        self.np_ = (nc - 2) * ni + 2
        starts = np.arange(ni) * (nc - 2)
        self.windows = starts[:, None] + np.arange(nc)[None, :]
        local = 0.5 * self.ell * (z + 1.0)  # nodes of window 0 measured from a
        x = np.empty(self.np_)
        for mu in range(ni):
            x[self.windows[mu]] = self.a + mu * s * self.ell + local
        x[0], x[-1] = self.a, self.b
        self.x = x
        d1, d2 = diff_matrices(nc)
        self.d1 = d1 * (2.0 / self.ell)
        self.d2 = d2 * (2.0 / self.ell) ** 2  # = 4/ell^2 * D2, as in eq. (4.5)
        self.bc = self._neumann_elimination()

    # ------------------------------------------------------------------ sizes
    @property
    def n(self) -> int:
        """Number of interior unknowns (size of D2hat)."""
        return self.np_ - 2

    @property
    def x_interior(self) -> np.ndarray:
        return self.x[1:-1]

    @property
    def bandwidth(self) -> int:
        return self.nc - 2

    # ---------------------------------------------------- set-up (NumPy/SciPy)
    def _neumann_elimination(self) -> np.ndarray:
        """Matrix P (2 x n) with [u_0, u_{np-1}] = P @ u_interior (eq. 4.6)."""
        npt, nc = self.np_, self.nc
        rows = np.zeros((2, npt))
        rows[0, self.windows[0]] = self.d1[0]
        rows[1, self.windows[-1]] = self.d1[-1]
        mb = rows[:, [0, npt - 1]]
        mi = rows[:, 1:-1]
        return -np.linalg.solve(mb, mi)

    def d2_full_rows(self) -> sp.csr_matrix:
        """Second derivative at the interior points, acting on all np_ values."""
        nc = self.nc
        r, c, v = [], [], []
        for mu in range(self.ni):
            for i in range(1, nc - 1):
                row = mu * (nc - 2) + i - 1
                r.extend([row] * nc)
                c.extend(self.windows[mu])
                v.extend(self.d2[i])
        return sp.csr_matrix((v, (r, c)), shape=(self.n, self.np_))

    def d2hat(self) -> sp.csr_matrix:
        """Reduced second-derivative operator with no-flux BC eliminated."""
        full = self.d2_full_rows().tocsc()
        inner = full[:, 1:-1]
        ends = full[:, [0, self.np_ - 1]].toarray()
        corr = sp.csr_matrix(ends @ self.bc)
        out = (inner + corr).tocsr()
        out.eliminate_zeros()
        return out

    def interpolate(self, u_full: np.ndarray, xq: np.ndarray) -> np.ndarray:
        """Evaluate the piecewise Chebyshev interpolant (eqs. 2.25-2.28) at xq.

        ``u_full`` holds all ``np_`` values (use :meth:`extend` on interior
        data).  Barycentric formula on the window containing each point.
        Used to compare solutions computed on different grids.
        """
        u_full = np.asarray(u_full)
        xq = np.atleast_1d(np.asarray(xq, dtype=float))
        nc = self.nc
        s = 0.5 * (lobatto_points(nc)[nc - 2] + 1.0) * self.ell
        mu = np.clip(np.floor((xq - self.a) / s).astype(int), 0, self.ni - 1)
        wb = (-1.0) ** np.arange(nc)
        wb[0] *= 0.5
        wb[-1] *= 0.5
        nodes = self.x[self.windows[mu]]  # (q, nc)
        vals = u_full[self.windows[mu]]
        diff = xq[:, None] - nodes
        exact = np.isclose(diff, 0.0, atol=1e-14 * max(1.0, abs(self.b - self.a)))
        diff[exact] = 1.0
        c = wb / diff
        out = (c * vals).sum(1) / c.sum(1)
        hit = exact.any(1)
        out[hit] = vals[hit][exact[hit]]
        return out

    # ------------------------------------------------------------ JAX kernels
    def ops(self, dtype=None):
        """Return jittable closures ``(extend, apply_d2hat)``.

        Both act along a given ``axis`` of an N-d array, so the same grid
        object serves every dimension of a tensor-product domain.
        """
        dtype = dtype or jnp.result_type(float)
        win = jnp.asarray(self.windows.reshape(-1))
        d2i_t = jnp.asarray(self.d2[1:-1].T, dtype=dtype)  # (nc, nc-2)
        bc = jnp.asarray(self.bc, dtype=dtype)  # (2, n)
        ni, nc = self.ni, self.nc

        def extend(v, axis):
            v = jnp.moveaxis(v, axis, -1)
            ends = v @ bc.T  # (..., 2)
            full = jnp.concatenate([ends[..., :1], v, ends[..., 1:]], axis=-1)
            return jnp.moveaxis(full, -1, axis)

        def apply_d2hat(v, axis):
            v = jnp.moveaxis(v, axis, -1)
            ends = v @ bc.T
            full = jnp.concatenate([ends[..., :1], v, ends[..., 1:]], axis=-1)
            w = jnp.take(full, win, axis=-1).reshape(full.shape[:-1] + (ni, nc))
            out = (w @ d2i_t).reshape(v.shape)  # batched small dense GEMMs
            return jnp.moveaxis(out, -1, axis)

        return extend, apply_d2hat

    def ops_d1(self, dtype=None):
        """Return a jittable ``apply_d1hat(v, axis)``: first derivative at the
        interior points of interior data, with the no-flux end values
        rebuilt first (same windowed batched-GEMM layout as ``apply_d2hat``).
        Needed for the anisotropic/phase-field operator (mixed derivatives
        and grad(phi) . D grad(E) terms)."""
        dtype = dtype or jnp.result_type(float)
        win = jnp.asarray(self.windows.reshape(-1))
        d1i_t = jnp.asarray(self.d1[1:-1].T, dtype=dtype)  # (nc, nc-2)
        bc = jnp.asarray(self.bc, dtype=dtype)
        ni, nc = self.ni, self.nc

        def apply_d1hat(v, axis):
            v = jnp.moveaxis(v, axis, -1)
            ends = v @ bc.T
            full = jnp.concatenate([ends[..., :1], v, ends[..., 1:]], axis=-1)
            w = jnp.take(full, win, axis=-1).reshape(full.shape[:-1] + (ni, nc))
            out = (w @ d1i_t).reshape(v.shape)
            return jnp.moveaxis(out, -1, axis)

        return apply_d1hat


def extend_all(v, grids, dtype=None):
    """Rebuild the full (boundary-inclusive) array from interior values."""
    for axis, g in enumerate(grids):
        ext, _ = g.ops(dtype)
        v = ext(v, axis)
    return v
