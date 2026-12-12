"""Phase fields from NIfTI segmentations (MRI / CT masks).

Pipeline
--------
1. :func:`load_segmentation` reads the label volume with nibabel and keeps the
   voxel size and the affine.
2. :func:`signed_distance` turns a binary mask into a signed distance d to the
   tissue surface (negative inside, positive outside, in physical units),
   with :func:`scipy.ndimage.distance_transform_edt`.
3. :func:`phase_field_on_grid` interpolates d (which is smoother than the
   mask) onto the Chebyshev multidomain nodes and sets

       phi = 1/2 (1 - tanh(d / w)),

   the same profile as :func:`cmdjax.anisotropic.cylinder_phase_field` with
   r - R replaced by the distance to the real anatomy.  The interface width w
   is the same everywhere and the shape does not shrink, unlike a blurred mask.

Coordinates
-----------
Everything is done in the *voxel frame*: array axis k is the physical axis k,
x_k = i_k * spacing_k (voxel centres, origin at voxel (0, 0, 0)), optionally
multiplied by ``scale`` (e.g. 0.1 to go from mm to cm).  This frame is the
scanner frame up to the rotation and translation in the affine; use
:meth:`Segmentation.to_world` to map simulation points back to scanner
coordinates.  The simulation box is built in this frame with
:func:`grids_for_mask`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from .multidomain import Grid1D


@dataclass
class Segmentation:
    """A label volume with its geometry.

    labels : integer array (nx, ny, nz).
    spacing : physical voxel size per axis, already multiplied by ``scale``.
    affine : the 4x4 NIfTI voxel-to-world affine (world units of the file).
    scale : factor applied to file units to get simulation units.
    """
    labels: np.ndarray
    spacing: tuple
    affine: np.ndarray
    scale: float = 1.0

    @property
    def shape(self):
        return self.labels.shape

    def mask(self, labels=None):
        """Boolean mask of the given label value(s); None means all labels > 0."""
        if labels is None:
            return self.labels > 0
        return np.isin(self.labels, np.atleast_1d(labels))

    def axes(self):
        """Physical coordinates of the voxel centres along each axis."""
        return [np.arange(n) * h for n, h in zip(self.shape, self.spacing)]

    def to_world(self, points):
        """Map simulation points (..., 3) in the voxel frame to world (scanner)
        coordinates in file units using the affine."""
        p = np.asarray(points, dtype=float) / self.scale
        ijk = p / (np.asarray(self.spacing) / self.scale)
        return ijk @ self.affine[:3, :3].T + self.affine[:3, 3]


def load_segmentation(path, scale=1.0):
    """Read a NIfTI label file (``.nii`` or ``.nii.gz``) with nibabel.

    ``scale`` converts file units (usually mm, see the header's xyzt_units)
    to simulation units.  Labels are rounded to integers."""
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover
        raise ImportError("reading NIfTI needs nibabel: pip install nibabel "
                          "(or pip install -e .[nifti])") from exc
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected a 3-D label volume, got shape {data.shape}")
    labels = np.rint(data).astype(np.int32)
    zooms = tuple(float(z) * scale for z in img.header.get_zooms()[:3])
    return Segmentation(labels, zooms, np.asarray(img.affine, dtype=float), float(scale))


def save_segmentation(path, labels, spacing, affine=None):
    """Write a label volume to NIfTI (handy for synthetic test geometries)."""
    import nibabel as nib
    if affine is None:
        affine = np.diag(list(spacing) + [1.0])
    img = nib.Nifti1Image(np.asarray(labels, dtype=np.int16), affine)
    img.header.set_zooms(tuple(spacing))
    nib.save(img, str(path))


def signed_distance(mask, spacing, smooth=0.0):
    """Signed distance to the surface of a binary mask, in physical units.

    Negative inside, positive outside.  The surface is placed half a voxel
    outside the boundary voxel centres, so a mask of n voxels has length
    n*h.  ``smooth`` > 0 applies a Gaussian of that many voxels to d, which
    removes the voxel staircase (keep it at or below about 1)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("empty mask")
    spacing = tuple(float(h) for h in spacing)
    half = 0.5 * min(spacing)
    d_out = ndimage.distance_transform_edt(~mask, sampling=spacing)
    d_in = ndimage.distance_transform_edt(mask, sampling=spacing)
    d = np.where(mask, -(d_in - half), d_out - half)
    if smooth > 0:
        d = ndimage.gaussian_filter(d, smooth, mode="nearest")
    return d


def tanh_profile(d, width):
    """phi = 1/2 (1 - tanh(d / width))."""
    return 0.5 * (1.0 - np.tanh(np.asarray(d) / width))


def bounding_box(mask, spacing, margin=0.0):
    """((lo_x, hi_x), (lo_y, hi_y), (lo_z, hi_z)) of the mask in the voxel
    frame, including the voxel half-widths, enlarged by ``margin``."""
    idx = np.argwhere(mask)
    lo, hi = idx.min(0), idx.max(0)
    h = np.asarray(spacing, dtype=float)
    return tuple(((lo[k] - 0.5) * h[k] - margin, (hi[k] + 0.5) * h[k] + margin)
                 for k in range(3))


def grids_for_mask(mask, spacing, nc=4, h=None, ni=None, margin=None, width=None):
    """Chebyshev multidomain grids that cover the mask's bounding box.

    Give either a target mean point spacing ``h`` (default: the voxel size)
    or the number of subdomains per axis ``ni`` (an int or 3 ints).
    ``margin`` defaults to 3 interface widths (``width``, default 2 h) plus
    one h, so that phi has decayed to ~1e-3 at the box faces.
    """
    spacing = np.asarray(spacing, dtype=float)
    hh = float(h) if h is not None else float(spacing.min())
    if width is None:
        width = 2.0 * hh
    if margin is None:
        margin = 3.0 * width + hh
    box = bounding_box(mask, spacing, margin)
    grids = []
    for k, (a, b) in enumerate(box):
        if ni is not None:
            n_k = int(np.atleast_1d(ni)[k] if np.ndim(ni) else ni)
        else:
            n_k = max(1, int(np.ceil(((b - a) / hh - 1) / (nc - 2))))
        grids.append(Grid1D(float(a), float(b), n_k, nc))
    return grids


def _sample(volume, axes, grids, outside):
    pts = [g.x_interior for g in grids]
    interp = RegularGridInterpolator(axes, volume, method="linear",
                                     bounds_error=False, fill_value=None)
    P = np.stack(np.meshgrid(*pts, indexing="ij"), axis=-1)
    out = interp(P.reshape(-1, 3)).reshape(P.shape[:-1])
    if outside is not None:
        lo = np.array([a[0] for a in axes])
        hi = np.array([a[-1] for a in axes])
        off = ((P < lo) | (P > hi)).any(-1)
        out = np.where(off, outside(out), out)
    return out


def distance_on_grid(d, spacing, grids):
    """Interpolate a voxel signed distance onto the interior Chebyshev nodes
    (trilinear).  Nodes outside the image get at least the distance of the
    nearest image voxel (i.e. they are outside the tissue)."""
    axes = [np.arange(n) * h for n, h in zip(d.shape, spacing)]
    big = float(np.abs(d).max())
    return _sample(d, axes, grids, outside=lambda v: np.maximum(v, big))


def phase_field_on_grid(mask, spacing, grids, width, smooth=1.0):
    """phi on the interior grid of ``grids`` from a voxel mask."""
    d = signed_distance(mask, spacing, smooth=smooth)
    return tanh_profile(distance_on_grid(d, spacing, grids), width)


def phase_field_from_nifti(path, labels=None, nc=4, h=None, ni=None, width=None,
                           margin=None, smooth=1.0, scale=1.0):
    """One call: NIfTI file -> (grids, phi, segmentation).

    labels : label value(s) that make up the tissue (None: everything > 0).
    nc, h, ni, margin : grid options, see :func:`grids_for_mask`.
    width : interface width w (default 2 mean grid spacings).  Keep it well
        below the thinnest wall you need to resolve.
    smooth : Gaussian smoothing of the distance, in voxels.
    scale : file units -> simulation units (e.g. 0.1 for mm -> cm).
    """
    seg = load_segmentation(path, scale=scale)
    mask = seg.mask(labels)
    grids = grids_for_mask(mask, seg.spacing, nc=nc, h=h, ni=ni, margin=margin, width=width)
    if width is None:
        width = 2.0 * np.mean([(g.b - g.a) / (g.np_ - 1) for g in grids])
    phi = phase_field_on_grid(mask, seg.spacing, grids, width, smooth=smooth)
    return grids, phi, seg


def synthetic_ventricles(h=1.0, rv=True, base_z=20.0, pad=4.0):
    """A synthetic truncated-ellipsoid LV (optionally with an RV attached)
    for testing.  Long axis +z (apex at the bottom), units of mm-like size.

    Returns (labels, spacing) with labels 0 background, 1 LV cavity,
    2 RV cavity, 3 myocardium."""
    xmax = (56.0 if rv else 33.0) + pad
    ax = [np.arange(-33.0 - pad, xmax + h / 2, h), np.arange(-33.0 - pad, 33.0 + pad + h / 2, h),
          np.arange(-50.0 - pad, base_z + pad + h / 2, h)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    lv_out = (X**2 + Y**2) / 33.0**2 + Z**2 / 50.0**2 < 1
    lv_in = (X**2 + Y**2) / 25.0**2 + Z**2 / 43.0**2 < 1
    labels = np.zeros(X.shape, np.int16)
    labels[lv_out] = 3
    labels[lv_in] = 1
    if rv:
        rv_out = ((X - 20) / 36.0) ** 2 + (Y / 30.0) ** 2 + (Z / 46.0) ** 2 < 1
        rv_in = ((X - 20) / 31.0) ** 2 + (Y / 25.0) ** 2 + (Z / 41.0) ** 2 < 1
        labels[rv_out & ~lv_out] = 3
        labels[rv_in & ~lv_out] = 2
    labels[Z > base_z] = 0
    return labels, (h, h, h)
