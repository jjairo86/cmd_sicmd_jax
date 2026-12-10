import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import cmdjax as cj

# ----------------------------------------------------------------- solvers
@pytest.mark.parametrize("backend", cj.BACKENDS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_solver_backends_agree(backend, axis):
    g = cj.Grid1D(0.0, 120.0, 30, 6)
    c = 0.3
    a = sp.identity(g.n, format="csr") - c * g.d2hat()
    _, d2 = g.ops()
    solve = cj.make_solver(a, backend, bandwidth=g.bandwidth, matvec=lambda v, ax: v - c * d2(v, ax))
    shape = [5, 3, 4]
    shape[axis] = g.n
    b = np.random.default_rng(axis).standard_normal(shape)
    x = np.asarray(solve(jnp.asarray(b), axis))
    ax_ = np.moveaxis(x, axis, 0)
    res = np.einsum("ij,j...->i...", a.toarray(), ax_) - np.moveaxis(b, axis, 0)
    assert np.abs(res).max() < (1e-9 if backend == "bicgstab" else 1e-12)


# ------------------------------------------------- linear diffusion (exact)
class Heat:
    """Pure diffusion: u_t = D u_xx (no reaction), exact Neumann modes."""
    names = ("u",)

    def __init__(self, d=1.0):
        self.diffusion = d

    def reaction(self, state):
        return (jnp.zeros_like(state[0]),)


@pytest.mark.parametrize("method,dt,solver", [("cmd", 1e-4, "dense"),
                                              ("sicmd", 1e-3, "dense"),
                                              ("sicmd", 1e-3, "banded"),
                                              ("sicmd", 1e-3, "lu")])
def test_heat_1d(method, dt, solver):
    L, k, t = 10.0, 2 * np.pi / 10.0, 1.0
    g = cj.Grid1D(0.0, L, 8, 8)
    sim = cj.Simulation(g, Heat(), dt, method=method, solver=solver)
    u0 = jnp.asarray(np.cos(k * g.x_interior))
    (u,), _ = sim.run((u0,), t)
    exact = np.exp(-k * k * t) * np.cos(k * g.x_interior)
    # first order in time: error ~ dt * k^4 t e^{-k^2 t} / 2
    assert np.abs(np.asarray(u) - exact).max() < 2 * dt


@pytest.mark.parametrize("method,adi,dt", [("cmd", "pr", 1e-4), ("sicmd", "pr", 1e-2),
                                           ("sicmd", "lod", 1e-3)])
def test_heat_2d(method, adi, dt):
    gx, gy = cj.Grid1D(0.0, 10.0, 6, 8), cj.Grid1D(0.0, 6.0, 4, 8)
    kx, ky, t = np.pi / 10.0, 2 * np.pi / 6.0, 1.0
    sim = cj.Simulation([gx, gy], Heat(0.5), dt, method=method, adi=adi)
    X, Y = sim.coords()
    (u,), _ = sim.run((jnp.asarray(np.cos(kx * X) * np.cos(ky * Y)),), t)
    exact = np.exp(-0.5 * (kx**2 + ky**2) * t) * np.cos(kx * X) * np.cos(ky * Y)
    assert np.abs(np.asarray(u) - exact).max() < 5 * dt


def test_peaceman_rachford_is_second_order():
    gx = gy = cj.Grid1D(0.0, 10.0, 6, 8)
    k, t = np.pi / 5.0, 2.0
    errs = []
    for dt in (0.1, 0.05):
        sim = cj.Simulation([gx, gy], Heat(), dt, method="sicmd", adi="pr")
        X, Y = sim.coords()
        (u,), _ = sim.run((jnp.asarray(np.cos(k * X) * np.cos(k * Y)),), t)
        exact = np.exp(-2 * k * k * t) * np.cos(k * X) * np.cos(k * Y)
        errs.append(np.abs(np.asarray(u) - exact).max())
    assert errs[0] / errs[1] > 3.5


# --------------------------------------------------------------- cardiac
def _sig2(z):
    return (0.5 * (1.0 - np.tanh(0.5 * z))) ** 2


def test_karma_cmd_and_sicmd_agree():
    model = cj.Karma()
    out = []
    for method in ("cmd", "sicmd"):
        g = cj.Grid1D(0.0, 120.0, 50, 8)
        sim = cj.Simulation(g, model, 1e-3, method=method)
        x = g.x_interior
        st = (jnp.asarray(_sig2(4 * (x - 5))), jnp.full(g.n, 0.5))
        st, _ = sim.run(st, 100.0)
        out.append(np.asarray(st[0]))
    assert out[0].max() > 2.0  # an action potential exists
    assert np.abs(out[0] - out[1]).max() < 5e-2


def test_minimal_ventricular_propagates():
    model = cj.MinimalVentricular()
    g = cj.Grid1D(0.0, 200.0, 99, 4)
    sim = cj.Simulation(g, model, 1e-2, method="sicmd", solver="banded")
    x = g.x_interior
    st = (jnp.asarray(_sig2(4 * (x - 10)) - _sig2(4 * (x - 5))), jnp.ones(g.n), jnp.ones(g.n),
          jnp.zeros(g.n))
    st, _ = sim.run(st, 40.0)
    u = np.asarray(st[0])
    assert np.isfinite(u).all()
    assert u.max() > 1.0
    assert x[u > 0.5].max() > 60.0  # the front has travelled


# ---------------------------------------------------------------------- 3-D
@pytest.mark.parametrize("method,adi,dt", [("cmd", None, 1e-4), ("sicmd", "douglas", 1e-2),
                                           ("sicmd", "lod", 1e-3)])
def test_heat_3d(method, adi, dt):
    gx, gy, gz = cj.Grid1D(0.0, 10.0, 5, 8), cj.Grid1D(0.0, 6.0, 4, 8), cj.Grid1D(0.0, 4.0, 3, 8)
    kx, ky, kz, t = np.pi / 10.0, 2 * np.pi / 6.0, np.pi / 4.0, 0.5
    sim = cj.Simulation([gx, gy, gz], Heat(0.5), dt, method=method, adi=adi)
    X, Y, Z = sim.coords()
    u0 = np.cos(kx * X) * np.cos(ky * Y) * np.cos(kz * Z)
    (u,), _ = sim.run((jnp.asarray(u0),), t)
    exact = np.exp(-0.5 * (kx**2 + ky**2 + kz**2) * t) * u0
    assert np.abs(np.asarray(u) - exact).max() < 5 * dt


def test_3d_default_adi_is_douglas_and_pr_rejected():
    g = cj.Grid1D(0.0, 1.0, 2, 4)
    assert cj.Simulation([g, g, g], Heat(), 0.1).adi == "douglas"
    assert cj.Simulation([g, g], Heat(), 0.1).adi == "pr"
    with pytest.raises(ValueError):
        cj.Simulation([g, g, g], Heat(), 0.1, adi="pr")


@pytest.mark.parametrize("dims", [2, 3])
def test_douglas_is_second_order(dims):
    g = cj.Grid1D(0.0, 10.0, 6, 8)
    k, t = np.pi / 5.0, 2.0
    errs = []
    for dt in (0.1, 0.05):
        sim = cj.Simulation([g] * dims, Heat(), dt, method="sicmd", adi="douglas")
        xs = sim.coords()
        u0 = np.prod([np.cos(k * xi) for xi in xs], axis=0)
        (u,), _ = sim.run((jnp.asarray(u0),), t)
        exact = np.exp(-dims * k * k * t) * u0
        errs.append(np.abs(np.asarray(u) - exact).max())
    assert errs[0] / errs[1] > 3.5


def test_karma_3d_sicmd_matches_cmd():
    """A planar pulse in 3-D with LOD must reproduce 1-D SICMD on every line
    (the y and z solves leave y/z-constant data unchanged)."""
    model = cj.Karma()
    g1 = cj.Grid1D(0.0, 60.0, 25, 6)
    gt = cj.Grid1D(0.0, 5.0, 2, 4)
    x = g1.x_interior
    e1 = _sig2(4 * (x - 5))
    sim1 = cj.Simulation(g1, model, 1e-2, method="sicmd")
    s1, _ = sim1.run((jnp.asarray(e1), jnp.full(g1.n, 0.5)), 50.0)
    sim3 = cj.Simulation([g1, gt, gt], model, 1e-2, method="sicmd", adi="lod")
    e3 = np.broadcast_to(e1[:, None, None], sim3.shape)
    s3, _ = sim3.run((jnp.asarray(e3), jnp.full(sim3.shape, 0.5)), 50.0)
    np.testing.assert_allclose(np.asarray(s3[0]), np.asarray(s1[0])[:, None, None]
                               * np.ones(sim3.shape), atol=1e-8)
