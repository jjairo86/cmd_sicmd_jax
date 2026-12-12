import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from cmdjax import nifti as nf  # noqa: E402


def ball(h=1.0, r=10.0, n=32):
    ax = np.arange(n) * h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    c = ax[n // 2]
    rr = np.sqrt((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2)
    return rr < r, rr - r


def test_roundtrip_and_scale(tmp_path):
    mask, _ = ball()
    labels = np.where(mask, 3, 0)
    aff = np.array([[0, -1.0, 0, 5], [1.0, 0, 0, -2], [0, 0, 2.0, 7], [0, 0, 0, 1]])
    nf.save_segmentation(tmp_path / "b.nii.gz", labels, (1.0, 1.0, 2.0), affine=aff)
    seg = nf.load_segmentation(tmp_path / "b.nii.gz", scale=0.1)
    np.testing.assert_array_equal(seg.labels, labels)
    np.testing.assert_allclose(seg.spacing, (0.1, 0.1, 0.2))
    assert seg.mask(3).sum() == mask.sum() and seg.mask([1, 2]).sum() == 0
    # voxel (1, 2, 3) is at (0.1, 0.2, 0.6) in the simulation frame
    np.testing.assert_allclose(seg.to_world([0.1, 0.2, 0.6]), aff[:3, :3] @ [1, 2, 3] + aff[:3, 3])


def test_signed_distance_ball():
    mask, exact = ball()
    d = nf.signed_distance(mask, (1.0, 1.0, 1.0))
    band = np.abs(exact) < 4
    assert np.abs(d - exact)[band].max() < 0.8
    assert (d[mask] < 0.5).all() and (d[~mask] > -0.5).all()


def test_phase_field_from_nifti(tmp_path):
    mask, _ = ball(h=1.0, r=10.0, n=32)
    nf.save_segmentation(tmp_path / "b.nii", np.where(mask, 1, 0), (1.0, 1.0, 1.0))
    grids, phi, seg = nf.phase_field_from_nifti(tmp_path / "b.nii", labels=1, nc=6, h=1.0, width=1.5)
    # box = bounding box + margin, phi small at the faces
    for g, (lo, hi) in zip(grids, nf.bounding_box(mask, seg.spacing)):
        assert g.a < lo - 4 and g.b > hi + 4
    assert phi.shape == tuple(g.n for g in grids)
    assert phi.max() > 0.99
    for ax in range(3):
        assert np.take(phi, [0, -1], axis=ax).max() < 1e-2
    X, Y, Z = np.meshgrid(*[g.x_interior for g in grids], indexing="ij")
    c = 16.0
    r = np.sqrt((X - c) ** 2 + (Y - c) ** 2 + (Z - c) ** 2)
    exact = nf.tanh_profile(r - 10.0, 1.5)
    assert np.abs(phi - exact).max() < 0.25
    # the phi = 1/2 surface sits on the voxel surface on average
    assert abs(r[np.abs(phi - 0.5) < 0.1].mean() - 10.0) < 0.6


def test_synthetic_ventricles_labels():
    lab, sp = nf.synthetic_ventricles(h=2.0)
    assert set(np.unique(lab)) == {0, 1, 2, 3}
    lab1, _ = nf.synthetic_ventricles(h=2.0, rv=False)
    assert set(np.unique(lab1)) == {0, 1, 3}
