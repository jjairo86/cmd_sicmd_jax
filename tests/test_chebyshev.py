import numpy as np
import pytest

import cmdjax  # noqa: F401  (enables float64)
from cmdjax.chebyshev import diff_matrices, lobatto_points


@pytest.mark.parametrize("nc", [4, 5, 8, 16])
def test_points(nc):
    z = lobatto_points(nc)
    assert z[0] == -1.0 and z[-1] == 1.0
    assert np.all(np.diff(z) > 0)
    np.testing.assert_allclose(z, -z[::-1], atol=0)
    np.testing.assert_allclose(z, -np.cos(np.pi * np.arange(nc) / (nc - 1)), atol=1e-15)


@pytest.mark.parametrize("nc", [4, 6, 8, 12])
def test_exact_on_polynomials(nc):
    z = lobatto_points(nc)
    d1, d2 = diff_matrices(nc)
    for p in range(nc):  # degree <= nc-1 is differentiated exactly
        f = z**p
        df = p * z ** max(p - 1, 0) if p else 0 * z
        d2f = p * (p - 1) * z ** max(p - 2, 0) if p > 1 else 0 * z
        np.testing.assert_allclose(d1 @ f, df, atol=1e-11 * nc**2)
        np.testing.assert_allclose(d2 @ f, d2f, atol=1e-10 * nc**4)


def test_rows_annihilate_constants():
    d1, d2 = diff_matrices(10)
    np.testing.assert_allclose(d1.sum(1), 0, atol=1e-13)
    np.testing.assert_allclose(d2.sum(1), 0, atol=1e-12)
