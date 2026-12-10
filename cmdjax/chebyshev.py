"""Chebyshev-Gauss-Lobatto collocation on [-1, 1].

Points are ordered increasingly, z_i = -cos(pi i / N), i = 0..N, as in the
thesis (Sec. 2.2.1).  The differentiation matrices are those obtained by
differentiating the Lagrange/cardinal interpolants I_j(z) at the nodes
(eq. 2.32): D^(m)_{kj} = d^m I_j / dz^m (z_k).

Everything here is plain NumPy float64: it is set-up work done once.
"""
from __future__ import annotations

import numpy as np


def lobatto_points(nc: int) -> np.ndarray:
    """Return the ``nc`` Chebyshev-Lobatto points on [-1, 1], increasing."""
    if nc < 2:
        raise ValueError("need at least 2 points")
    n = nc - 1
    z = -np.cos(np.pi * np.arange(nc) / n)
    # make the middle point exactly 0 and the set exactly antisymmetric
    z = 0.5 * (z - z[::-1])
    return z


def diff_matrices(nc: int) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivative collocation matrices (nc x nc).

    Uses the closed form of the first-derivative matrix with the
    "negative sum trick" for the diagonal (rows of D annihilate constants),
    and D2 = D1 @ D1 with the same correction, which is the standard
    accurate way of building these (Trefethen, Spectral Methods in MATLAB;
    Baltensperger & Trummer 2003).
    """
    z = lobatto_points(nc)
    c = np.ones(nc)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** np.arange(nc)
    dz = z[:, None] - z[None, :]
    d1 = (c[:, None] / c[None, :]) / (dz + np.eye(nc))
    np.fill_diagonal(d1, 0.0)
    np.fill_diagonal(d1, -d1.sum(axis=1))
    d2 = d1 @ d1
    np.fill_diagonal(d2, 0.0)
    np.fill_diagonal(d2, -d2.sum(axis=1))
    return d1, d2
