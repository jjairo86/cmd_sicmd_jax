"""Linear-solver back-ends for the SICMD systems (I - c * D2hat) x = b.

With a fixed time step the matrix never changes, so every back-end factors
once at set-up time and only performs cheap solves inside the time loop.
In ADI the same 1-D matrix is solved independently on every grid line,
so all solves are *batched* along the remaining axes.

Back-ends (``solve(rhs, axis)`` solves along ``axis`` of an N-d array):

``"dense"``     Precomputed dense inverse; one GEMM per solve.  Fastest on a
                GPU for the grid sizes used in practice (n up to ~2000).
``"lu"``        Dense LU factors (``jax.scipy.linalg.lu_solve``): two
                triangular solves (TRSM), better conditioned than the inverse.
``"banded"``    Banded LU without pivoting computed once from the band
                (O(n * nc) memory), forward/back substitution with
                ``lax.scan`` vectorised over all lines.  This is the direct
                analogue of the CSR-stored L and U in the original Fortran
                and the one to use for very large n.
``"spsolve"``   ``jax.experimental.sparse.linalg.spsolve`` (cuSOLVER sparse
                QR on GPU, SciPy callback on CPU).  It refactorises on every
                call and has no ``vmap`` rule, so the batch is solved as one
                block-diagonal system.  Included for comparison only.
``"bicgstab"``  Matrix-free ``jax.scipy.sparse.linalg.bicgstab`` with the
                windowed operator (the matrix is not symmetric, so no CG).
                Useful when no factorisation is possible (e.g. variable
                coefficients), otherwise slower and inexact.
"""
from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

BACKENDS = ("dense", "lu", "banded", "spsolve", "bicgstab")


def _to_lines(rhs, axis):
    """Move ``axis`` first and flatten the rest: (n, batch)."""
    v = jnp.moveaxis(rhs, axis, 0)
    return v.reshape(v.shape[0], -1), v.shape


def _from_lines(x, shape, axis):
    return jnp.moveaxis(x.reshape(shape), 0, axis)


# --------------------------------------------------------------- banded LU
def banded_lu_nopivot(a: sp.spmatrix, kl: int, ku: int):
    """Doolittle LU of a banded matrix without pivoting, in band storage.

    Returns ``lband (n, kl)``, ``udiag (n,)``, ``uband (n, ku)`` with
    ``L[i, i-d] = lband[i, d-1]`` and ``U[i, i+d] = uband[i, d-1]``.
    No fill-in leaves the band because no rows are exchanged.
    """
    a = sp.csr_matrix(a)
    n = a.shape[0]
    w = kl + ku + 1
    ab = np.zeros((n, w))  # ab[i, j - i + kl] = A[i, j]
    coo = a.tocoo()
    off = coo.col - coo.row
    if off.min(initial=0) < -kl or off.max(initial=0) > ku:
        raise ValueError("matrix has entries outside the declared band")
    ab[coo.row, off + kl] = coo.data
    for k in range(n - 1):
        piv = ab[k, kl]
        if piv == 0.0:
            raise np.linalg.LinAlgError(f"zero pivot at row {k}; use 'lu' or 'dense'")
        urow = ab[k, kl:kl + ku + 1]
        for i in range(k + 1, min(k + kl, n - 1) + 1):
            j0 = k - i + kl
            l = ab[i, j0] / piv
            ab[i, j0:j0 + ku + 1] -= l * urow
            ab[i, j0] = l
    lband = np.stack([ab[:, kl - d] for d in range(1, kl + 1)], axis=1)
    uband = np.stack([ab[:, kl + d] for d in range(1, ku + 1)], axis=1)
    udiag = ab[:, kl].copy()
    for d in range(1, kl + 1):  # entries that point before row 0
        lband[:d, d - 1] = 0.0
    for d in range(1, ku + 1):  # entries that point past row n-1
        uband[n - d:, d - 1] = 0.0
    return lband, udiag, uband


def _banded_solve(lband, udiag, uband, b):
    """Solve LU x = b for b of shape (n, batch) with lax.scan."""
    kl, ku = lband.shape[1], uband.shape[1]
    batch = b.shape[1:]

    def fwd(carry, inp):
        li, bi = inp
        yi = bi - jnp.tensordot(li, carry, axes=1)
        carry = jnp.concatenate([yi[None], carry[:-1]], axis=0)
        return carry, yi

    c0 = jnp.zeros((kl,) + batch, b.dtype)
    _, y = jax.lax.scan(fwd, c0, (lband, b))

    def bwd(carry, inp):
        ui, di, yi = inp
        xi = (yi - jnp.tensordot(ui, carry, axes=1)) / di
        carry = jnp.concatenate([xi[None], carry[:-1]], axis=0)
        return carry, xi

    c0 = jnp.zeros((ku,) + batch, b.dtype)
    _, x = jax.lax.scan(bwd, c0, (uband, udiag, y), reverse=True)
    return x


# ------------------------------------------------------------------ factory
def make_solver(a: sp.spmatrix, backend: str = "dense", *, bandwidth: int | None = None,
                matvec=None, dtype=None, tol: float = 1e-12):
    """Build ``solve(rhs, axis)`` for the constant matrix ``a``.

    ``bandwidth`` is required for ``"banded"``; ``matvec(v, axis)`` (applying
    ``a`` along ``axis``) is required for ``"bicgstab"``.
    """
    dtype = dtype or jnp.result_type(float)
    a = sp.csr_matrix(a)
    n = a.shape[0]

    if backend == "dense":
        ainv_t = jnp.asarray(np.linalg.inv(a.toarray()).T, dtype=dtype)

        def solve(rhs, axis):
            v = jnp.moveaxis(rhs, axis, -1)
            return jnp.moveaxis(v @ ainv_t, -1, axis)

    elif backend == "lu":
        lu_piv = jax.scipy.linalg.lu_factor(jnp.asarray(a.toarray(), dtype=dtype))

        def solve(rhs, axis):
            b, shape = _to_lines(rhs, axis)
            return _from_lines(jax.scipy.linalg.lu_solve(lu_piv, b), shape, axis)

    elif backend == "banded":
        if bandwidth is None:
            raise ValueError("banded backend needs bandwidth")
        lb, ud, ub = banded_lu_nopivot(a, bandwidth, bandwidth)
        # sanity check: no pivoting can lose accuracy for some matrices
        rng = np.random.default_rng(0)
        xt = rng.standard_normal(n)
        xs = np.asarray(_banded_solve(jnp.asarray(lb), jnp.asarray(ud), jnp.asarray(ub),
                                      jnp.asarray(a @ xt)[:, None]))[:, 0]
        rel = np.abs(xs - xt).max() / np.abs(xt).max()
        if rel > 1e-8:
            warnings.warn(f"banded LU without pivoting is inaccurate (rel err {rel:.1e}); "
                          "prefer backend='lu'", RuntimeWarning, stacklevel=2)
        lb, ud, ub = (jnp.asarray(t, dtype=dtype) for t in (lb, ud, ub))

        def solve(rhs, axis):
            b, shape = _to_lines(rhs, axis)
            return _from_lines(_banded_solve(lb, ud, ub, b), shape, axis)

    elif backend == "spsolve":
        from jax.experimental.sparse.linalg import spsolve as _spsolve
        cache = {}

        def solve(rhs, axis):
            b, shape = _to_lines(rhs, axis)
            m = b.shape[1]
            if m not in cache:  # block-diagonal kron(I_m, A), lines contiguous
                big = sp.kron(sp.identity(m, format="csr"), a, format="csr")
                cache[m] = (jnp.asarray(big.data, dtype=dtype), jnp.asarray(big.indices),
                            jnp.asarray(big.indptr))
            data, ind, ptr = cache[m]
            x = _spsolve(data, ind, ptr, b.T.reshape(-1), tol=0.0)
            return _from_lines(x.reshape(m, n).T, shape, axis)

    elif backend == "bicgstab":
        if matvec is None:
            raise ValueError("bicgstab backend needs matvec")

        def solve(rhs, axis):
            x, _ = jax.scipy.sparse.linalg.bicgstab(lambda v: matvec(v, axis), rhs, x0=rhs,
                                                     tol=tol, atol=0.0, maxiter=1000)
            return x

    else:
        raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")

    return solve
