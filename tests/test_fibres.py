import numpy as np
import pytest

from cmdjax import fibres as fb
from cmdjax.nifti import synthetic_ventricles


def random_rot(n, seed=0):
    q = np.random.default_rng(seed).standard_normal((n, 4))
    return fb.quat_to_rot(q)


def test_quaternion_roundtrip():
    R = random_rot(200)
    np.testing.assert_allclose(fb.quat_to_rot(fb.rot_to_quat(R)), R, atol=1e-12)
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape),
                               atol=1e-12)


def test_bislerp_endpoints_and_axis_symmetry():
    Qa, Qb = random_rot(50, 1), random_rot(50, 2)
    flip = np.diag([-1.0, -1.0, 1.0])  # same axes, two arrows reversed

    def same_axes(A, B):
        return np.abs(np.abs(np.einsum("...ik,...ik->...k", A, B)) - 1).max() < 1e-9

    assert same_axes(fb.bislerp(Qa, Qb, 0.0), Qa)
    assert same_axes(fb.bislerp(Qa, Qb, 1.0), Qb)
    assert same_axes(fb.bislerp(Qa, Qb, 0.3), fb.bislerp(Qa @ flip, Qb, 0.3))


def cylinder_shell(r1=10.0, r2=16.0, L=12.0, h=1.0):
    ax = np.arange(-20.0, 20.0 + h / 2, h)
    az = np.arange(0.0, L + h / 2, h)
    X, Y, Z = np.meshgrid(ax, ax, az, indexing="ij")
    r = np.hypot(X, Y)
    myo = (r > r1) & (r < r2)
    endo = fb.boundary_layer(myo, r <= r1)
    epi = fb.boundary_layer(myo, r >= r2)
    base = myo & (Z == az[-1])
    apex = myo & (Z == az[0])
    return X, Y, Z, myo, endo & ~(base | apex), epi & ~(base | apex), base, apex


def test_single_wall_helix_angle():
    X, Y, Z, myo, endo, epi, base, apex = cylinder_shell()
    F = fb.ldrb(myo, endo, epi, base, apex, spacing=(1.0, 1.0, 1.0),
                alpha_endo=60.0, alpha_epi=-60.0, beta_endo=0.0, beta_epi=0.0)
    sel = myo & (np.abs(Z - 6.0) < 2.5)
    r = np.hypot(X, Y)[sel]
    th = np.stack([-Y[sel] / r, X[sel] / r, 0 * r], -1)
    f = F.f[sel]
    helix = np.degrees(np.arctan(np.sum(f * [0, 0, 1], -1) / np.sum(f * th, -1)))
    e = F.fields["phi_epi"][sel]
    expected = 60.0 - 120.0 * e  # linear transmural rule
    mid = (e > 0.15) & (e < 0.85)  # surface voxels have staircase gradients
    assert np.abs(helix - expected)[mid].max() < 0.5
    assert np.abs(helix - expected).max() < 6.0
    # orthonormal frames
    for a, b in ((F.f, F.s), (F.f, F.n), (F.s, F.n)):
        assert np.abs(np.sum(a * b, -1)[myo]).max() < 1e-10
    assert np.abs(np.linalg.norm(F.f[myo], axis=-1) - 1).max() < 1e-10


def test_bayer_transmural_blend_is_quadratic():
    # the paper's blend, with a total rotation below 90 degrees (no jump)
    X, Y, Z, myo, endo, epi, base, apex = cylinder_shell()
    F = fb.ldrb(myo, endo, epi, base, apex, alpha_endo=40.0, alpha_epi=-40.0,
                beta_endo=0.0, beta_epi=0.0, transmural="bayer")
    sel = myo & (np.abs(Z - 6.0) < 2.5)
    r = np.hypot(X, Y)[sel]
    th = np.stack([-Y[sel] / r, X[sel] / r, 0 * r], -1)
    f = F.f[sel]
    helix = np.degrees(np.arctan(f[:, 2] / np.sum(f * th, -1)))
    e = F.fields["phi_epi"][sel]
    mid = (e > 0.15) & (e < 0.85)
    assert np.abs(helix - (40.0 - 80.0 * e**2))[mid].max() < 0.5


def test_frame_angles_inverts_orient():
    G = random_rot(100, 5)
    a = np.random.default_rng(6).uniform(-1.5, 1.5, 100)
    b = np.random.default_rng(7).uniform(-1.5, 1.5, 100)
    a2, b2 = fb.frame_angles(G, fb.orient(G, a, b))
    np.testing.assert_allclose(a2, a, atol=1e-10)
    np.testing.assert_allclose(b2, b, atol=1e-10)


@pytest.mark.parametrize("rv", [False, True])
def test_ldrb_synthetic_ventricles(rv):
    lab, sp = synthetic_ventricles(h=2.5, rv=rv)
    F = fb.ldrb_from_labels(lab, myo=3, lv=1, rv=2 if rv else None, long_axis=(0, 0, 1),
                            spacing=sp)
    m = F.region
    assert m.sum() == (lab == 3).sum()
    assert np.isfinite(F.f[m]).all()
    assert np.abs(np.linalg.norm(F.f[m], axis=-1) - 1).max() < 1e-10
    psi = F.fields["psi"][m]
    assert psi.min() >= -1e-8 and psi.max() <= 1 + 1e-8
    if rv:
        d = F.fields["d"][m]
        assert 0.0 <= d.min() and d.max() <= 1.0 and d.max() > 0.9


def test_fibre_tensor_and_grid_interpolation():
    from cmdjax.multidomain import Grid1D
    R = random_rot(1, 3)[0]
    shape = (12, 10, 8)
    f, s, n = (np.broadcast_to(R[:, k], shape + (3,)) for k in range(3))
    D = fb.fibre_tensor(f, s, n, 1.2, 0.4, 0.1)
    full = np.array([[D[0, 0, 0, 0], D[3, 0, 0, 0], D[4, 0, 0, 0]],
                     [D[3, 0, 0, 0], D[1, 0, 0, 0], D[5, 0, 0, 0]],
                     [D[4, 0, 0, 0], D[5, 0, 0, 0], D[2, 0, 0, 0]]])
    np.testing.assert_allclose(full, R @ np.diag([1.2, 0.4, 0.1]) @ R.T, atol=1e-12)
    region = np.zeros(shape, bool)
    region[3:9, 3:7, 2:6] = True
    grids = [Grid1D(-2.0, 13.0, 3, 6), Grid1D(-2.0, 11.0, 3, 6), Grid1D(-2.0, 9.0, 2, 6)]
    Dg = fb.tensor_on_grid(np.where(region, D, 0.0), region, (1.0, 1.0, 1.0), grids)
    np.testing.assert_allclose(Dg, np.broadcast_to(D[:, :1, :1, :1], Dg.shape), atol=1e-12)


def test_five_label_scheme_with_base_label():
    # LV pool 1, RV pool 2, LV myo 3, RV myo 4, base 5 (a cap on the open top)
    lab, sp = synthetic_ventricles(h=2.5, base_z=20.0)
    ax = [np.arange(n) * h for n, h in zip(lab.shape, sp)]
    X = np.meshgrid(*ax, indexing="ij")[0] - 33.0 - 4.0
    lab = lab.copy()
    lab[(lab == 3) & (X > 33.0)] = 4
    top = int(np.argwhere(lab.any(axis=(0, 1)))[-1, 0])
    cap = np.zeros(lab.shape, bool)
    cap[:, :, top + 1] = lab[:, :, top] > 0
    lab[cap] = 5
    F = fb.ldrb_from_labels(lab, myo=[3, 4], lv=1, rv=2, base=5, spacing=sp)
    s = fb.surfaces_from_labels(lab, [3, 4], 1, 2, base=5, spacing=sp)
    np.testing.assert_allclose(s["long_axis"], [0, 0, 1], atol=0.2)
    assert s["base"].any() and not (s["base"] & s["epi"]).any()
    m = F.region
    assert np.isfinite(F.f[m]).all()
    psi = F.fields["psi"]
    assert psi[s["base"]].min() > 0.99 and psi[s["apex"]].max() < 0.01
