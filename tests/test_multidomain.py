import jax.numpy as jnp
import numpy as np
import pytest

import cmdjax  # noqa: F401
from cmdjax.multidomain import Grid1D, extend_all

CONFIGS = [(1, 8), (3, 4), (25, 8), (74, 4), (10, 16)]


@pytest.mark.parametrize("ni,nc", CONFIGS)
def test_grid_layout(ni, nc):
    g = Grid1D(0.0, 120.0, ni, nc)
    assert g.np_ == (nc - 2) * ni + 2
    assert g.x[0] == 0.0 and g.x[-1] == 120.0
    assert np.all(np.diff(g.x) > 0)
    # every window holds the Lobatto nodes of an interval of length ell
    from cmdjax.chebyshev import lobatto_points
    z = lobatto_points(nc)
    for w in g.windows:
        xw = g.x[w]
        np.testing.assert_allclose(xw, xw[0] + 0.5 * g.ell * (z + 1), atol=1e-12)
    # window interiors partition the global interior points
    inner = np.sort(g.windows[:, 1:-1].ravel())
    np.testing.assert_array_equal(inner, np.arange(1, g.np_ - 1))


@pytest.mark.parametrize("ni,nc", CONFIGS)
def test_d2hat_matrix_matches_windowed_kernel(ni, nc):
    g = Grid1D(0.0, 120.0, ni, nc)
    _, app = g.ops()
    v = np.random.default_rng(0).standard_normal(g.n)
    np.testing.assert_allclose(np.asarray(app(jnp.asarray(v), 0)), g.d2hat() @ v,
                               atol=1e-11 * np.abs(g.d2).max())


@pytest.mark.parametrize("ni,nc", CONFIGS)
def test_bandwidth(ni, nc):
    g = Grid1D(0.0, 120.0, ni, nc)
    r, c = g.d2hat().nonzero()
    assert np.abs(r - c).max() <= max(g.bandwidth, g.n - 1 if ni == 1 else 0)


@pytest.mark.parametrize("ni,nc,tol", [(25, 8, 1e-8), (10, 16, 1e-9), (150, 4, 1e-4)])
def test_spectral_accuracy_neumann_mode(ni, nc, tol):
    g = Grid1D(0.0, 120.0, ni, nc)
    k = 3 * np.pi / 120.0
    u = np.cos(k * g.x)
    _, app = g.ops()
    lap = np.asarray(app(jnp.asarray(u[1:-1]), 0))
    assert np.abs(lap + k * k * u[1:-1]).max() / k**2 < tol


def test_extension_enforces_no_flux():
    g = Grid1D(0.0, 10.0, 6, 6)
    v = np.random.default_rng(1).standard_normal(g.n)
    full = np.asarray(extend_all(jnp.asarray(v), [g]))
    np.testing.assert_allclose(full[1:-1], v)
    assert abs(g.d1[0] @ full[g.windows[0]]) < 1e-12
    assert abs(g.d1[-1] @ full[g.windows[-1]]) < 1e-12


def test_extend_2d_along_each_axis():
    gx, gy = Grid1D(0, 1, 3, 5), Grid1D(0, 2, 4, 4)
    v = np.random.default_rng(2).standard_normal((gx.n, gy.n))
    full = np.asarray(extend_all(jnp.asarray(v), [gx, gy]))
    assert full.shape == (gx.np_, gy.np_)
    np.testing.assert_allclose(full[1:-1, 1:-1], v)


def test_interpolation():
    g = Grid1D(0.0, 120.0, 25, 8)
    xq = np.linspace(0, 120, 777)
    np.testing.assert_allclose(g.interpolate(np.sin(0.1 * g.x), xq), np.sin(0.1 * xq), atol=1e-10)
    np.testing.assert_allclose(g.interpolate(g.x**2, g.x), g.x**2, rtol=1e-14)
