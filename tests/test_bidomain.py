import jax.numpy as jnp
import numpy as np
import pytest

import cmdjax as cj
from cmdjax.anisotropic import cylinder_phase_field
from cmdjax.bidomain import (Bidomain, FastDiagonalization, equal_anisotropy_monodomain,
                             flux_laplacian_1d, tensor_components)
from cmdjax.tensor_cmd import TensorCMD


class Heat:
    names = ("u",)
    diffusion = 1.0

    def reaction(self, state):
        return (jnp.zeros_like(state[0]),)


def grids2(ni=8, nc=6, length=20.0):
    return [cj.Grid1D(0.0, length, ni, nc), cj.Grid1D(0.0, 0.8 * length, ni, nc)]


def rotated(theta, a, b):
    f = np.array([np.cos(theta), np.sin(theta)])
    s = np.array([-np.sin(theta), np.cos(theta)])
    return a * np.outer(f, f) + b * np.outer(s, s)


def variable_tensors(X, Y):
    th = 0.4 + 0.3 * np.sin(2 * np.pi * Y / Y.max())
    f = np.stack([np.cos(th), np.sin(th)])
    s = np.stack([-np.sin(th), np.cos(th)])

    def t(a, b):
        return np.stack([a * f[i] * f[j] + b * s[i] * s[j] for i, j in ((0, 0), (1, 1), (0, 1))])

    return t(1.0, 0.15), t(0.7, 0.35)


def test_tensor_components():
    assert tensor_components(0.5, 2, (3, 4)).shape == (3, 3, 4)
    d = tensor_components(np.array([[2.0, 0.1], [0.1, 1.0]]), 2, (3, 4))
    np.testing.assert_allclose(d[:, 1, 2], [2.0, 1.0, 0.1])
    d3 = tensor_components(np.eye(3), 3, (2, 2, 2))
    assert d3.shape == (6, 2, 2, 2)
    np.testing.assert_allclose(d3[3:], 0.0)


@pytest.mark.parametrize("basis", ["flux", "d2"])
def test_fdm_spectrum(basis):
    gs = grids2(6, 8)
    fdm = FastDiagonalization(gs, jnp.float64, basis=basis)
    for lam in fdm.lam:
        assert lam[0] == 0.0
        assert (lam.real[1:] < 0).all()


def test_fdm_inverts_constant_operator():
    # box, constant diagonal tensors: the preconditioner is the exact inverse
    gs = grids2()
    sim = Bidomain(gs, Heat(), 0.1, np.diag([1.0, 0.2]), np.diag([0.5, 0.4]), precond="fdm")
    X, Y = sim.coords()
    v = np.exp(-((X - 8) ** 2 + (Y - 7) ** 2) / 6)
    assert sim.krylov_iterations(v, "elliptic") <= 3
    assert sim.krylov_iterations(v, "parabolic") <= 3
    assert sim.krylov_iterations(v, "coupled") <= 3


def _dense(op, shape):
    n = int(np.prod(shape))
    cols = [np.asarray(op(jnp.asarray(np.eye(n)[k].reshape(shape)))).ravel() for k in range(n)]
    return np.array(cols).T


def test_elliptic_matches_dense_solve_and_gauge():
    gs = grids2(4, 6, 12.0)
    probe = Bidomain(gs, Heat(), 0.1, 1.0, 1.0)
    X, Y = probe.coords()
    si, se = variable_tensors(X, Y)
    phi = cylinder_phase_field(X, Y, (6.0, 4.8), 4.5, 0.8)
    sim = Bidomain(gs, Heat(), 0.1, si, se, phi=phi, tol=1e-12, maxiter=50)
    v = jnp.asarray(np.exp(-((X - 5) ** 2 + (Y - 5) ** 2) / 4))
    u = np.asarray(sim.solve_elliptic(v))
    A = _dense(lambda x: sim.div_k_grad(x, sim.k_s), sim.shape)
    b = -np.asarray(sim.div_k_grad(v, sim.k_i)).ravel()
    w = np.asarray(sim.w).ravel()
    # gauge-augmented dense system
    aug = A + sim.c_gauge * np.outer(np.ones_like(w), w)
    ud = np.linalg.solve(aug, b)
    ud -= w @ ud
    assert abs(float(jnp.vdot(sim.w, jnp.asarray(u)))) < 1e-12
    assert np.abs(u.ravel() - ud).max() < 1e-7 * np.abs(ud).max()


def test_equal_anisotropy_reduces_to_monodomain():
    gs = [cj.Grid1D(0.0, 10.0, 4, 6), cj.Grid1D(0.0, 8.0, 3, 6), cj.Grid1D(0.0, 6.0, 3, 6)]
    probe = TensorCMD(gs, Heat(), 1e-3, 1.0)
    X, Y, Z = probe.coords()
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    si = q @ np.diag([1.0, 0.3, 0.2]) @ q.T
    si = si[:, :, None, None, None] * (1.0 + 0.2 * np.cos(np.pi * Z / 6))
    lam = 1.5
    v0 = np.exp(-((X - 5) ** 2 + (Y - 4) ** 2 + (Z - 3) ** 2) / 3)
    dt = 2e-3
    mono = TensorCMD(gs, Heat(), dt, equal_anisotropy_monodomain(si, lam))
    bi = Bidomain(gs, Heat(), dt, si, lam * si, parabolic="explicit", tol=1e-12, maxiter=50)
    st = bi.initial_state(v0)
    u0 = np.asarray(st[-1])
    ref = -v0 / (1 + lam)
    ref -= np.asarray(bi.w).ravel() @ ref.ravel()
    assert np.abs(u0 - ref).max() < 1e-8
    stb, _ = bi.run(st, 20 * dt)
    (vm,), _ = mono.run((jnp.asarray(v0),), 20 * dt)
    assert np.abs(np.asarray(stb[0]) - np.asarray(vm)).max() < 1e-8


def _integral(sim, f):
    w = np.asarray(cj.extend_all(jnp.asarray(f), sim.grids))
    for ax in reversed(range(len(sim.grids))):
        w = np.trapezoid(w, sim.grids[ax].x, axis=ax)
    return w


@pytest.mark.parametrize("scheme,parabolic", [("decoupled", "implicit"), ("coupled", "implicit")])
def test_implicit_large_step_stable_and_conservative(scheme, parabolic):
    gs = grids2(10, 6, 30.0)
    probe = Bidomain(gs, Heat(), 0.1, 1.0, 1.0)
    X, Y = probe.coords()
    si, se = rotated(0.5, 1.0, 0.1), rotated(0.5, 0.6, 0.3)
    phi = cylinder_phase_field(X, Y, (15.0, 12.0), 10.0, 1.2)
    sim = Bidomain(gs, Heat(), 1.0, si, se, phi=phi)
    dt_exp = sim.max_stable_dt()
    dt = 20 * dt_exp
    sim = Bidomain(gs, Heat(), dt, si, se, phi=phi, scheme=scheme, parabolic=parabolic,
                   tol=1e-11, maxiter=40)
    v0 = np.exp(-((X - 15) ** 2 + (Y - 12) ** 2) / 8)
    st = sim.initial_state(v0)
    st, _ = sim.run(st, 30 * dt)
    v = np.asarray(st[0])
    assert np.isfinite(v).all()
    assert v.max() < v0.max()
    i0 = _integral(sim, phi * v0)
    i1 = _integral(sim, phi * v)
    assert abs(i1 - i0) / i0 < 5e-3  # same bound as the TensorCMD test


def test_coupled_and_decoupled_agree_as_dt_shrinks():
    gs = grids2(8, 6, 24.0)
    probe = Bidomain(gs, Heat(), 0.1, 1.0, 1.0)
    X, Y = probe.coords()
    si, se = variable_tensors(X, Y)
    v0 = np.exp(-((X - 12) ** 2 + (Y - 9) ** 2) / 5)
    t_end = 2.0
    diffs = []
    for dt in (0.2, 0.1, 0.05):
        out = []
        for scheme in ("decoupled", "coupled"):
            sim = Bidomain(gs, Heat(), dt, si, se, scheme=scheme, tol=1e-12, maxiter=50)
            st, _ = sim.run(sim.initial_state(v0), t_end)
            out.append(np.asarray(st[0]))
        diffs.append(np.abs(out[0] - out[1]).max())
    rates = np.log2(np.array(diffs[:-1]) / np.array(diffs[1:]))
    assert (rates > 0.8).all(), (diffs, rates)


def test_karma_bath_runs():
    gs = grids2(10, 4, 40.0)
    probe = Bidomain(gs, cj.Karma(), 0.1, 1.0, 1.0)
    X, Y = probe.coords()
    phi = cylinder_phase_field(X, Y, (20.0, 16.0), 12.0, 1.5)
    sim = Bidomain(gs, cj.Karma(), 0.1, rotated(0.3, 2.0, 0.2), rotated(0.3, 1.2, 0.6),
                   phi=phi, sigma_bath=1.0)
    e0 = np.where((X - 20) ** 2 + (Y - 16) ** 2 < 25, 2.5, 0.0)
    st = sim.initial_state(e0, 0.0)
    st, _ = sim.run(st, 5.0)
    assert all(np.isfinite(np.asarray(s)).all() for s in st)
    assert float(st[0].max()) > 1.5  # the wave is propagating
    assert sim.elliptic_residual(st[0], sim.solve_elliptic(st[0], st[-1])) < 1e-6


def _karma_disc(**kw):
    gs = grids2(10, 4, 40.0)
    probe = Bidomain(gs, cj.Karma(), 0.1, 1.0, 1.0)
    X, Y = probe.coords()
    phi = cylinder_phase_field(X, Y, (20.0, 16.0), 12.0, 1.5)
    sim = Bidomain(gs, cj.Karma(), 0.1, rotated(0.3, 2.0, 0.2), rotated(0.3, 1.2, 0.6),
                   phi=phi, **kw)  # insulated (sigma_bath=None)
    e0 = np.where((X - 12) ** 2 + (Y - 16) ** 2 < 25, 2.5, 0.0)
    st = sim.initial_state(e0, 0.0)
    st, _ = sim.run(st, 4.0)
    return sim, st


def test_default_precond_is_fdm():
    sim, _ = _karma_disc()
    assert sim.precond == "fdm"


@pytest.mark.parametrize("opts,v_tol", [(dict(extrapolate=True), 1e-4),
                                        (dict(extrapolate=True, solve_every=2), 1e-2),
                                        (dict(solve_every=3), 2e-2)])
def test_extrapolate_and_solve_every_match_tight_solve(opts, v_tol):
    ref, st_ref = _karma_disc(tol=1e-11, restart=60, maxiter=40)
    sim, st = _karma_disc(**opts)
    assert sim.has_aux and len(st) == len(st_ref) + 1
    assert len(sim.gates(st)) == len(ref.gates(st_ref)) == 1
    v, vr = np.asarray(st[0]), np.asarray(st_ref[0])
    assert np.abs(v - vr).max() < v_tol * (vr.max() - vr.min())
    up, us, n = st[-2]
    assert int(n) == 40
    if sim.solve_every == 1:  # u_e is the latest solve
        assert np.abs(np.asarray(st[-1]) - np.asarray(us)).max() == 0.0


def test_extrapolate_needs_decoupled():
    gs = grids2()
    with pytest.raises(ValueError):
        Bidomain(gs, Heat(), 0.1, 1.0, 1.0, scheme="coupled", extrapolate=True)
