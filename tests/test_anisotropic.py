import jax.numpy as jnp
import numpy as np
import pytest

import cmdjax as cj
from cmdjax.anisotropic import AnisotropicCMD, cylinder_phase_field


class Heat:
    names = ("u",)
    diffusion = 1.0

    def reaction(self, state):
        return (jnp.zeros_like(state[0]),)


def grids():
    return [cj.Grid1D(0.0, 10.0, 5, 8), cj.Grid1D(0.0, 8.0, 4, 8), cj.Grid1D(0.0, 5.0, 3, 8)]


def mode(sim, kx, ky, kz):
    X, Y, Z = sim.coords()
    return X, Y, Z, np.cos(kx * X) * np.cos(ky * Y) * np.cos(kz * Z)


def test_isotropic_limit_matches_laplacian():
    gs = grids()
    an = AnisotropicCMD(gs, Heat(), 1e-3, 0.7, 0.7, 0.7)
    iso = cj.Simulation(gs, Heat(), 1e-3, method="cmd")
    v = jnp.asarray(np.random.default_rng(0).standard_normal(an.shape))
    np.testing.assert_allclose(np.asarray(an.diffusion_term(v)),
                               0.7 * np.asarray(iso.laplacian(v)), atol=1e-9)


@pytest.mark.parametrize("dtheta", [0.0, 120.0])
def test_rotating_tensor_on_smooth_mode(dtheta):
    gs = grids()
    dp, dn, dt_ = 1.2, 0.3, 0.5
    an = AnisotropicCMD(gs, Heat(), 1e-3, dp, dn, dt_, delta_theta_deg=dtheta)
    kx, ky, kz = np.pi / 5, np.pi / 4, np.pi / 5
    X, Y, Z, u = mode(an, kx, ky, kz)
    uxx, uyy, uzz = -kx**2 * u, -ky**2 * u, -kz**2 * u
    uxy = kx * ky * np.sin(kx * X) * np.sin(ky * Y) * np.cos(kz * Z)
    th = np.deg2rad(dtheta) * (-0.5 + Z / 5.0)
    c, s = np.cos(th), np.sin(th)
    d11, d22, d12 = dp * c**2 + dn * s**2, dp * s**2 + dn * c**2, (dp - dn) * c * s
    exact = d11 * uxx + 2 * d12 * uxy + d22 * uyy + dt_ * uzz
    got = np.asarray(an.diffusion_term(jnp.asarray(u)))
    assert np.abs(got - exact).max() < 1e-5


def test_phase_field_cylinder():
    gs = [cj.Grid1D(0.0, 40.0, 12, 6), cj.Grid1D(0.0, 40.0, 12, 6), cj.Grid1D(0.0, 4.0, 2, 4)]
    probe = AnisotropicCMD(gs, Heat(), 1e-3, 1.0, 0.25, 0.25)
    X, Y, _ = probe.coords()
    phi = cylinder_phase_field(X, Y, (20.0, 20.0), 14.0, 1.5)
    an = AnisotropicCMD(gs, Heat(), 1e-3, 1.0, 0.25, 0.25, phi=phi)
    inside = np.asarray(an.mask) > 0
    # a constant is a steady state
    assert np.abs(np.asarray(an.diffusion_term(jnp.ones(an.shape)))).max() < 1e-10
    # outside points are frozen; a bump diffuses without blowing up
    bump = jnp.asarray(np.exp(-((X - 20) ** 2 + (Y - 20) ** 2) / 20.0) * inside)
    (u,), _ = an.run((bump,), 1.0)
    u = np.asarray(u)
    assert np.isfinite(u).all()
    np.testing.assert_array_equal(u[~inside], 0.0)
    assert u.max() < np.asarray(bump).max()
    # no flux through the tissue surface: the phi-weighted integral is conserved
    xs = [g.x_interior for g in gs]

    def integral(v):
        w = phi * v
        for ax in (2, 1, 0):
            w = np.trapezoid(w, xs[ax], axis=ax)
        return w

    i0, i1 = integral(np.asarray(bump)), integral(u)
    assert abs(i1 - i0) / i0 < 1e-3
