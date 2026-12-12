import jax.numpy as jnp
import numpy as np

import cmdjax as cj
from cmdjax.anisotropic import AnisotropicCMD, cylinder_phase_field
from cmdjax.tensor_cmd import TensorCMD, as_components


class Heat:
    names = ("u",)
    diffusion = 1.0

    def reaction(self, state):
        return (jnp.zeros_like(state[0]),)


def grids():
    return [cj.Grid1D(0.0, 10.0, 5, 8), cj.Grid1D(0.0, 8.0, 4, 8), cj.Grid1D(0.0, 5.0, 3, 8)]


def cosmode(X, Y, Z):
    return np.cos(np.pi * X / 5) * np.cos(np.pi * Y / 4) * np.cos(np.pi * Z / 5)


def test_as_components():
    d = as_components(np.eye(3)[:, :, None, None, None] * 2.0, (2, 3, 4))
    assert d.shape == (6, 2, 3, 4)
    np.testing.assert_allclose(d[:3], 2.0)
    np.testing.assert_allclose(d[3:], 0.0)
    np.testing.assert_allclose(as_components(0.5, (2, 2, 2))[:3], 0.5)


def test_isotropic_constant_tensor():
    gs = grids()
    sim = TensorCMD(gs, Heat(), 1e-3, 0.7)
    X, Y, Z = sim.coords()
    u = cosmode(X, Y, Z)
    lam = (np.pi / 5) ** 2 + (np.pi / 4) ** 2 + (np.pi / 5) ** 2
    got = np.asarray(sim.diffusion_term(jnp.asarray(u)))
    assert np.abs(got + 0.7 * lam * u).max() < 1e-5


def test_matches_anisotropic_cmd_away_from_faces():
    # same rotating tensor; the two codes differ only in the box-face
    # condition (n.D grad E = 0 here, dE/dn = 0 there)
    gs = grids()
    an = AnisotropicCMD(gs, Heat(), 1e-3, 1.2, 0.3, 0.5, delta_theta_deg=120.0)
    sh = an.shape
    d = np.stack([np.broadcast_to(np.asarray(a), sh) for a in
                  (an.d11, an.d22, np.full(sh, 0.5), an.d12, np.zeros(sh), np.zeros(sh))])
    tc = TensorCMD(gs, Heat(), 1e-3, d)
    X, Y, Z = tc.coords()
    u = jnp.asarray(cosmode(X, Y, Z))
    inner = (X > 2.5) & (X < 7.5) & (Y > 2.5) & (Y < 5.5)
    diff = np.asarray(tc.diffusion_term(u) - an.diffusion_term(u))
    assert np.abs(diff[inner]).max() < 1e-5


def test_manufactured_variable_full_tensor():
    gs = grids()
    probe = TensorCMD(gs, Heat(), 1e-3, 1.0)
    X, Y, Z = probe.coords()
    p = np.pi
    sx, sy, sz = np.sin(p * X / 10), np.sin(p * Y / 8), np.sin(p * Z / 5)
    cx, cy, cz = np.cos(p * X / 10), np.cos(p * Y / 8), np.cos(p * Z / 5)
    # off-diagonals vanish on the faces, so n.D grad u = 0 there
    D = np.stack([1 + 0.3 * np.cos(Y), 1 + 0.2 * np.sin(Z), 0.5 + 0.01 * X,
                  0.2 * sx * sy, 0.1 * sx * sz, 0.15 * sy * sz])
    kx, ky, kz = p / 5, p / 4, p / 5
    u = cosmode(X, Y, Z)
    ux = -kx * np.sin(kx * X) * np.cos(ky * Y) * np.cos(kz * Z)
    uy = -ky * np.cos(kx * X) * np.sin(ky * Y) * np.cos(kz * Z)
    uz = -kz * np.cos(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)
    uxx, uyy, uzz = -kx**2 * u, -ky**2 * u, -kz**2 * u
    uxy = kx * ky * np.sin(kx * X) * np.sin(ky * Y) * np.cos(kz * Z)
    uxz = kx * kz * np.sin(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)
    uyz = ky * kz * np.cos(kx * X) * np.sin(ky * Y) * np.sin(kz * Z)
    # derivatives of D
    dxx_x, dyy_y, dzz_z = 0.0, 0.0, 0.0
    dxy_x, dxy_y = 0.2 * (p / 10) * cx * sy, 0.2 * (p / 8) * sx * cy
    dxz_x, dxz_z = 0.1 * (p / 10) * cx * sz, 0.1 * (p / 5) * sx * cz
    dyz_y, dyz_z = 0.15 * (p / 8) * cy * sz, 0.15 * (p / 5) * sy * cz
    exact = (D[0] * uxx + D[1] * uyy + D[2] * uzz
             + 2 * (D[3] * uxy + D[4] * uxz + D[5] * uyz)
             + (dxx_x + dxy_y + dxz_z) * ux
             + (dxy_x + dyy_y + dyz_z) * uy
             + (dxz_x + dyz_y + dzz_z) * uz)
    got = np.asarray(TensorCMD(gs, Heat(), 1e-3, D).diffusion_term(jnp.asarray(u)))
    assert np.abs(got - exact).max() < 1e-4


def test_phase_field_conservation_and_stability():
    gs = [cj.Grid1D(0.0, 40.0, 12, 6), cj.Grid1D(0.0, 40.0, 12, 6), cj.Grid1D(0.0, 12.0, 4, 6)]
    probe = TensorCMD(gs, Heat(), 1e-3, 1.0)
    X, Y, Z = probe.coords()
    phi = cylinder_phase_field(X, Y, (20.0, 20.0), 14.0, 1.5)
    rng = np.random.default_rng(1)
    a = rng.standard_normal((3, 3))
    q, _ = np.linalg.qr(a)
    D = q @ np.diag([1.0, 0.3, 0.2]) @ q.T  # constant, fully coupled
    sim = TensorCMD(gs, Heat(), 1.0, D[:, :, None, None, None], phi=phi)
    assert np.abs(np.asarray(sim.diffusion_term(jnp.ones(sim.shape)))).max() < 1e-10
    dt = sim.max_stable_dt()
    assert 1e-3 < dt < 10
    sim = TensorCMD(gs, Heat(), dt, D[:, :, None, None, None], phi=phi)
    inside = np.asarray(sim.mask) > 0
    bump = jnp.asarray(np.exp(-((X - 20) ** 2 + (Y - 20) ** 2 + (Z - 6) ** 2) / 20.0) * inside)
    (u,), _ = sim.run((bump,), 400 * dt)
    u = np.asarray(u)
    assert np.isfinite(u).all() and u.max() < np.asarray(bump).max()
    def integral(v):  # over the whole box, end values rebuilt
        w = np.asarray(cj.extend_all(jnp.asarray(phi * v), gs))
        for ax in (2, 1, 0):
            w = np.trapezoid(w, gs[ax].x, axis=ax)
        return w

    i0, i1 = integral(np.asarray(bump)), integral(u)
    assert abs(i1 - i0) / i0 < 5e-3
