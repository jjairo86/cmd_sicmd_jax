"""Rule-based myocardial fibres on a voxel grid (Bayer et al. 2012, LDRB).

J. D. Bayer, R. C. Blake, G. Plank, N. A. Trayanova, "A novel rule-based
algorithm for assigning myocardial fiber orientation to computational heart
models", Ann. Biomed. Eng. 40 (2012) 2243-2254.

Algorithm (Laplace-Dirichlet rule-based):

* Four Laplace problems on the myocardium (no-flux elsewhere):
  phi_epi (1 on epi, 0 on LV and RV endo), phi_lv (1 on LV endo, 0 on epi and
  RV endo), phi_rv (1 on RV endo, 0 on epi and LV endo), and the apex-to-base
  coordinate psi (0 at the apex, 1 on the base).  The first three share one
  matrix.
* d = phi_rv / (phi_lv + phi_rv) locates a point between the two cavities.
* Local frames: ``axis(grad psi, -grad phi_lv)``, ``axis(grad psi, grad phi_rv)``
  and ``axis(grad psi, grad phi_epi)`` (circumferential, apico-basal,
  transmural), each rotated by the helix angle alpha about the transmural
  direction and the sheet angle beta about the fibre:
  alpha_s(d) = a_endo (1 - 2d) in the septum, alpha_w(e) = a_endo (1 - e)
  + a_epi e through the wall (same for beta).
* The LV and RV frames are blended with ``bislerp`` (quaternion slerp that
  picks the closest of the 8 axis-equivalent rotations) by d, and the result
  with the epicardial frame by phi_epi.  By default the transmural blend
  interpolates the angles linearly instead of bislerping the rotated frames
  (``transmural="linear"``, see :func:`ldrb`), which avoids a known jump of
  the original when alpha_endo - alpha_epi > 90 degrees.

Columns of the final frame: fibre f, sheet s, sheet normal n.  The tensor is
D = D_f f f^T + D_s s s^T + D_n n n^T (:func:`fibre_tensor`); it is
interpolated component-wise to the Chebyshev grid with
:func:`tensor_on_grid`, which avoids the sign ambiguity of fibre vectors.

Without an RV (``rv_endo=None``) the same code is a single-wall rule: one
endo and one epi surface (a single ventricle, a slab, a cylinder shell).

These rules are for ventricles.  Atria need their own rule sets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

_FACE = ndimage.generate_binary_structure(3, 1)


# --------------------------------------------------------------- surfaces
def boundary_layer(region, neighbour):
    """Voxels of ``region`` that share a face with ``neighbour``."""
    return region & ndimage.binary_dilation(neighbour, _FACE)


def surfaces_from_labels(labels, myo, lv, rv=None, base=None, long_axis=None,
                         spacing=(1.0, 1.0, 1.0), base_thickness=None, apex_radius=None):
    """Build the Dirichlet surfaces of LDRB from a label volume.

    labels : integer array.
    myo, lv, rv : label value(s) of the myocardium, LV cavity and RV cavity
        (``rv=None`` for a single ventricle).
    base : label value(s) that cap the base (e.g. a valve-plane label); the
        myocardium voxels touching it form the base.  Alternatively give
    long_axis : 3-vector pointing from apex to base, in voxel-frame axes.
        The base is then the myocardium within ``base_thickness`` (default
        2 voxels) of its most basal point.
    The apex is the myocardium farthest from the base along the long axis
    (a ball of ``apex_radius``, default 2 voxels).  Cavity and background
    voxels touching base voxels are not counted as endo/epi.

    Returns dict with boolean arrays myo, lv_endo, rv_endo (or None), epi,
    base, apex.
    """
    labels = np.asarray(labels)
    m = np.isin(labels, np.atleast_1d(myo))
    lvc = np.isin(labels, np.atleast_1d(lv))
    rvc = np.isin(labels, np.atleast_1d(rv)) if rv is not None else np.zeros_like(m)
    h = np.asarray(spacing, dtype=float)
    pts = np.argwhere(m) * h
    if base is not None:
        cap = np.isin(labels, np.atleast_1d(base))
        base_v = boundary_layer(m, cap)
        if not base_v.any():
            raise ValueError("no myocardium touches the base label")
        ax = np.argwhere(base_v).mean(0) * h - pts.mean(0)
        ax /= np.linalg.norm(ax)
    elif long_axis is not None:
        ax = np.asarray(long_axis, dtype=float)
        ax /= np.linalg.norm(ax)
        proj = pts @ ax
        bt = base_thickness if base_thickness is not None else 2.0 * h.min()
        base_v = np.zeros_like(m)
        sel = proj >= proj.max() - bt
        base_v[tuple(np.argwhere(m)[sel].T)] = True
        cap = np.zeros_like(m)
    else:
        raise ValueError("give either base (label) or long_axis")
    proj = pts @ ax
    apex_pt = pts[np.argmin(proj)]
    ar = apex_radius if apex_radius is not None else 2.0 * h.min()
    apex_v = np.zeros_like(m)
    near = np.linalg.norm(pts - apex_pt, axis=1) <= ar
    apex_v[tuple(np.argwhere(m)[near].T)] = True

    # endo / epi, excluding the base rim
    not_base = ~base_v
    lv_endo = boundary_layer(m, lvc) & not_base
    rv_endo = (boundary_layer(m, rvc) & not_base) if rv is not None else None
    background = ~(m | lvc | rvc | cap)
    epi = boundary_layer(m, background) & not_base & ~lv_endo
    if rv_endo is not None:
        epi &= ~rv_endo
    return dict(myo=m, lv_endo=lv_endo, rv_endo=rv_endo, epi=epi, base=base_v,
                apex=apex_v, long_axis=ax)


# --------------------------------------------------------------- Laplace
def _laplacian(region, spacing):
    """7-point Laplacian (negative definite part) restricted to ``region``
    with no-flux on its boundary.  Returns (L, index map)."""
    idx = -np.ones(region.shape, dtype=np.int64)
    n = int(region.sum())
    idx[region] = np.arange(n)
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    for ax in range(3):
        w = 1.0 / spacing[ax] ** 2
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[ax] = slice(0, -1)
        sl_b[ax] = slice(1, None)
        a, b = idx[tuple(sl_a)], idx[tuple(sl_b)]
        both = (a >= 0) & (b >= 0)
        ia, ib = a[both], b[both]
        rows += [ia, ib]
        cols += [ib, ia]
        vals += [np.full(ia.size, w), np.full(ia.size, w)]
        np.add.at(diag, ia, -w)
        np.add.at(diag, ib, -w)
    rows = np.concatenate(rows + [np.arange(n)])
    cols = np.concatenate(cols + [np.arange(n)])
    vals = np.concatenate(vals + [diag])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), idx


class _LaplaceSolver:
    """Solves L u = 0 on ``region`` with u fixed on ``fixed`` voxels; the
    reduced matrix is factorised (or preconditioned) once for many
    right-hand sides."""

    def __init__(self, region, fixed, spacing, method="auto", tol=1e-8):
        L, idx = _laplacian(region, spacing)
        self.idx = idx
        self.region = region
        f = fixed[region]
        self.free, self.fix = np.flatnonzero(~f), np.flatnonzero(f)
        A = -L[self.free][:, self.free]  # SPD
        self.B = L[self.free][:, self.fix]
        n = A.shape[0]
        if method == "auto":
            method = "direct" if n <= 200_000 else "cg"
        self.method, self.tol = method, tol
        if method == "direct":
            self._solve = spla.factorized(A.tocsc())
        elif method == "cg":
            try:
                import pyamg  # optional, much faster for large volumes
                ml = pyamg.smoothed_aggregation_solver(A.tocsr())
                M = ml.aspreconditioner()
            except ImportError:
                M = sp.diags(1.0 / A.diagonal())

            def _solve(b, A=A, M=M):
                x, info = spla.cg(A, b, rtol=tol, maxiter=20 * n, M=M)
                if info != 0:
                    raise RuntimeError(f"Laplace CG did not converge (info={info})")
                return x
            self._solve = _solve
        else:
            raise ValueError("method must be 'auto', 'direct' or 'cg'")

    def solve(self, values_on_fixed):
        """values_on_fixed: full-size array, read on the fixed voxels."""
        g = values_on_fixed[self.region][self.fix]
        u = np.zeros(self.region.sum())
        u[self.fix] = g
        u[self.free] = self._solve(self.B @ g)
        out = np.zeros(self.region.shape)
        out[self.region] = u
        return out


def _extend(u, region):
    """Fill values outside ``region`` with the nearest value inside, so that
    finite-difference gradients at the boundary are one-sided-like."""
    _, ind = ndimage.distance_transform_edt(~region, return_indices=True)
    return u[tuple(ind)]


def _grad(u, region, spacing):
    g = np.gradient(_extend(u, region), *spacing)
    return np.stack(g, axis=-1)


# --------------------------------------------------------------- rotations
def _normalize(v, eps=1e-12):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def axis_frame(u, v):
    """Bayer's ``axis``: columns (e0, e1, e2) = (circumferential, apico-basal,
    transmural) from the apico-basal gradient u and transmural gradient v."""
    e1 = _normalize(u)
    e2 = _normalize(v - np.sum(e1 * v, -1, keepdims=True) * e1)
    e0 = np.cross(e1, e2)
    return np.stack([e0, e1, e2], axis=-1)


def orient(Q, alpha, beta):
    """Rotate frame Q by alpha about e2 (transmural) then beta about the new
    e0 (fibre).  Angles in radians, broadcastable."""
    ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)
    z, o = np.zeros_like(ca * cb), np.ones_like(ca * cb)
    R = np.stack([
        np.stack([ca * o, -sa * cb, sa * sb], -1),
        np.stack([sa * o, ca * cb, -ca * sb], -1),
        np.stack([z, sb * o, cb * o], -1),
    ], axis=-2)
    return Q @ R


def rot_to_quat(R):
    """Rotation matrices (..., 3, 3) -> unit quaternions (..., 4) as (w, x, y, z)."""
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = np.empty(R.shape[:-2] + (4,))
    c0 = t > 0
    c1 = ~c0 & (m[..., 0, 0] >= m[..., 1, 1]) & (m[..., 0, 0] >= m[..., 2, 2])
    c2 = ~c0 & ~c1 & (m[..., 1, 1] >= m[..., 2, 2])
    c3 = ~(c0 | c1 | c2)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.sqrt(np.maximum(t + 1.0, 0)) * 2
        q0 = np.stack([0.25 * s, (m[..., 2, 1] - m[..., 1, 2]) / s,
                       (m[..., 0, 2] - m[..., 2, 0]) / s, (m[..., 1, 0] - m[..., 0, 1]) / s], -1)
        s = np.sqrt(np.maximum(1.0 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 0)) * 2
        q1 = np.stack([(m[..., 2, 1] - m[..., 1, 2]) / s, 0.25 * s,
                       (m[..., 0, 1] + m[..., 1, 0]) / s, (m[..., 0, 2] + m[..., 2, 0]) / s], -1)
        s = np.sqrt(np.maximum(1.0 + m[..., 1, 1] - m[..., 0, 0] - m[..., 2, 2], 0)) * 2
        q2 = np.stack([(m[..., 0, 2] - m[..., 2, 0]) / s, (m[..., 0, 1] + m[..., 1, 0]) / s,
                       0.25 * s, (m[..., 1, 2] + m[..., 2, 1]) / s], -1)
        s = np.sqrt(np.maximum(1.0 + m[..., 2, 2] - m[..., 0, 0] - m[..., 1, 1], 0)) * 2
        q3 = np.stack([(m[..., 1, 0] - m[..., 0, 1]) / s, (m[..., 0, 2] + m[..., 2, 0]) / s,
                       (m[..., 1, 2] + m[..., 2, 1]) / s, 0.25 * s], -1)
    for c, qq in ((c0, q0), (c1, q1), (c2, q2), (c3, q3)):
        q[c] = qq[c]
    return _normalize(q)


def quat_to_rot(q):
    w, x, y, z = np.moveaxis(_normalize(q), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=-2)


def _qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], -1)


def bislerp(Qa, Qb, t):
    """Bayer's bidirectional slerp between frames Qa and Qb (..., 3, 3) with
    weight t in [0, 1] (t = 0 gives Qa).  Among the rotations equivalent to
    Qa up to flipping two axes (8 quaternions with sign), the one closest to
    Qb is interpolated, so fibres are treated as axes, not arrows."""
    qa, qb = rot_to_quat(Qa), rot_to_quat(Qb)
    units = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    cands = np.stack([_qmul(qa, np.broadcast_to(u, qa.shape)) for u in units], -2)  # (...,4,4)
    dots = np.einsum("...ki,...i->...k", cands, qb)
    k = np.argmax(np.abs(dots), axis=-1)
    qm = np.take_along_axis(cands, k[..., None, None], axis=-2)[..., 0, :]
    dot = np.take_along_axis(dots, k[..., None], axis=-1)[..., 0]
    qm = np.where(dot[..., None] < 0, -qm, qm)
    dot = np.abs(dot)
    t = np.asarray(t, dtype=float)[..., None]
    theta = np.arccos(np.clip(dot, -1.0, 1.0))[..., None]
    s = np.sin(theta)
    small = s < 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / s)
        wb = np.where(small, t, np.sin(t * theta) / s)
    return quat_to_rot(wa * qm + wb * qb)


def _wrap90(a):
    """Wrap angles (radians) to (-pi/2, pi/2]: fibres and sheets are axes."""
    return np.pi / 2 - np.mod(np.pi / 2 - a, np.pi)


def frame_angles(G, Q):
    """Angles (alpha, beta) such that orient(G, alpha, beta) has the same axes
    as Q, both wrapped to (-pi/2, pi/2].  alpha comes from the fibre (first
    column of Q) in the (e0, e1) plane of G; beta from the sheet normal."""
    f, n = Q[..., 0], Q[..., 2]
    g0, g1, g2 = G[..., 0], G[..., 1], G[..., 2]
    a = _wrap90(np.arctan2(np.sum(f * g1, -1), np.sum(f * g0, -1)))
    ca, sa = np.cos(a), np.sin(a)
    u = sa[..., None] * g0 - ca[..., None] * g1
    b = _wrap90(np.arctan2(np.sum(n * u, -1), np.sum(n * g2, -1)))
    return a, b


# --------------------------------------------------------------- LDRB
@dataclass
class Fibres:
    """Fibre frame on the voxel grid.  f, s, n: (nx, ny, nz, 3) unit vectors
    (zero outside ``region``); the Laplace fields are kept for inspection."""
    f: np.ndarray
    s: np.ndarray
    n: np.ndarray
    region: np.ndarray
    spacing: tuple
    fields: dict


def ldrb(myo, lv_endo, epi, base, apex, rv_endo=None, spacing=(1.0, 1.0, 1.0),
         alpha_endo=40.0, alpha_epi=-50.0, beta_endo=-65.0, beta_epi=25.0,
         transmural="linear", method="auto", tol=1e-8):
    """Laplace-Dirichlet rule-based fibres (Bayer et al. 2012).

    All surface arguments are boolean voxel arrays inside ``myo`` (see
    :func:`surfaces_from_labels`).  Angles in degrees; the defaults are the
    values of Bayer et al. (2012).  A common simpler choice is
    alpha = +60 / -60 and beta = 0.  ``rv_endo=None`` gives the single-wall
    rule (one endo surface).

    transmural : how the endo and epi frames are blended through the wall.
        ``"bayer"`` is the paper: bislerp(Q_endo, orient(Q_epi, alpha_w(e)), e).
        Because bislerp treats frames as axes, it jumps (through a
        longitudinal fibre) wherever the two rotated frames differ by more
        than 90 degrees, e.g. for alpha = +60/-60, and its helix angle is
        a_endo + e^2 (a_epi - a_endo), not linear.  ``"linear"`` (default)
        bislerps the un-rotated frames, measures the endo fibre's angles in
        that frame (wrapped to (-90, 90]) and interpolates the angles linearly
        in e, so the helix angle goes a_endo -> a_epi through 0
        (circumferential mid-wall).  Both agree on the endo and epi surfaces.

    Returns :class:`Fibres`.
    """
    myo = np.asarray(myo, bool)
    spacing = tuple(float(h) for h in spacing)
    has_rv = rv_endo is not None and np.asarray(rv_endo).any()
    rv_endo = np.asarray(rv_endo, bool) if has_rv else np.zeros_like(myo)
    walls = lv_endo | epi | rv_endo
    tr = _LaplaceSolver(myo, walls, spacing, method, tol)
    phi_epi = tr.solve(epi.astype(float))
    phi_lv = tr.solve(lv_endo.astype(float))
    phi_rv = tr.solve(rv_endo.astype(float)) if has_rv else np.zeros_like(phi_lv)
    ab = _LaplaceSolver(myo, base | apex, spacing, method, tol)
    psi = ab.solve(base.astype(float))

    sel = myo
    g_psi = _grad(psi, myo, spacing)[sel]
    g_epi = _grad(phi_epi, myo, spacing)[sel]
    g_lv = _grad(phi_lv, myo, spacing)[sel]
    e = phi_epi[sel]
    deg = np.pi / 180.0
    ae, aw, be, bw = alpha_endo * deg, alpha_epi * deg, beta_endo * deg, beta_epi * deg

    if transmural not in ("linear", "bayer"):
        raise ValueError("transmural must be 'linear' or 'bayer'")
    q_lv0 = axis_frame(g_psi, -g_lv)
    if has_rv:
        g_rv = _grad(phi_rv, myo, spacing)[sel]
        with np.errstate(invalid="ignore", divide="ignore"):
            d = phi_rv[sel] / (phi_lv[sel] + phi_rv[sel])
        d = np.clip(np.nan_to_num(d, nan=0.0), 0.0, 1.0)
        a_s, b_s = ae * (1 - 2 * d), be * (1 - 2 * d)
        q_rv0 = axis_frame(g_psi, g_rv)
        q_endo = bislerp(orient(q_lv0, a_s, b_s), orient(q_rv0, a_s, b_s), d)
        q_endo0 = bislerp(q_lv0, q_rv0, d)
    else:
        d = np.zeros_like(e)
        q_endo = orient(q_lv0, ae, be)
        q_endo0 = q_lv0
    q_epi0 = axis_frame(g_psi, g_epi)
    if transmural == "bayer":
        Q = bislerp(q_endo, orient(q_epi0, ae * (1 - e) + aw * e, be * (1 - e) + bw * e), e)
    else:
        G = bislerp(q_endo0, q_epi0, e)
        a_end, b_end = frame_angles(G, q_endo)
        Q = orient(G, a_end * (1 - e) + aw * e, b_end * (1 - e) + bw * e)

    def full(v):
        out = np.zeros(myo.shape + (3,))
        out[sel] = v
        return out

    dd = np.zeros(myo.shape)
    dd[sel] = d
    return Fibres(full(Q[..., 0]), full(Q[..., 1]), full(Q[..., 2]), myo, spacing,
                  dict(phi_epi=phi_epi, phi_lv=phi_lv, phi_rv=phi_rv, psi=psi, d=dd))


def ldrb_from_labels(labels, myo, lv, rv=None, base=None, long_axis=None,
                     spacing=(1.0, 1.0, 1.0), **kw):
    """:func:`surfaces_from_labels` followed by :func:`ldrb`.  Keyword
    arguments ``base_thickness`` and ``apex_radius`` go to the former, the
    rest (angles, solver) to the latter."""
    skw = {k: kw.pop(k) for k in ("base_thickness", "apex_radius") if k in kw}
    s = surfaces_from_labels(labels, myo, lv, rv, base, long_axis, spacing, **skw)
    return ldrb(s["myo"], s["lv_endo"], s["epi"], s["base"], s["apex"],
                rv_endo=s["rv_endo"], spacing=spacing, **kw)


# --------------------------------------------------------------- tensors
def fibre_tensor(f, s, n, d_fibre, d_sheet, d_normal):
    """D = d_f f f^T + d_s s s^T + d_n n n^T as (6, ...) components in the
    order xx, yy, zz, xy, xz, yz (see :mod:`cmdjax.tensor_cmd`)."""
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    return np.stack([d_fibre * f[..., i] * f[..., j] + d_sheet * s[..., i] * s[..., j]
                     + d_normal * n[..., i] * n[..., j] for i, j in pairs])


def tensor_on_grid(d_vox, region, spacing, grids, smooth=1.0):
    """Interpolate voxel tensor components (6, nx, ny, nz) to the interior
    Chebyshev nodes of ``grids`` (voxel-frame coordinates, as in
    :mod:`cmdjax.nifti`).

    Values outside ``region`` are first filled with the nearest tissue value,
    so D is continuous across the phase-field interface, then each component
    is smoothed by a Gaussian of ``smooth`` voxels (spectral derivatives of
    phi D grad E prefer a smooth D) and interpolated trilinearly."""
    _, ind = ndimage.distance_transform_edt(~region, return_indices=True)
    axes = [np.arange(n) * h for n, h in zip(region.shape, spacing)]
    P = np.stack(np.meshgrid(*[g.x_interior for g in grids], indexing="ij"), -1)
    lo = np.array([a[0] for a in axes])
    hi = np.array([a[-1] for a in axes])
    Pc = np.clip(P, lo, hi)  # beyond the image: constant extension
    out = np.empty((6,) + P.shape[:-1])
    for c in range(6):
        v = d_vox[c][tuple(ind)]
        if smooth > 0:
            v = ndimage.gaussian_filter(v, smooth, mode="nearest")
        out[c] = RegularGridInterpolator(axes, v, method="linear")(Pc.reshape(-1, 3)).reshape(P.shape[:-1])
    return out


def helix_angle(f, circ, long_axis_dir):
    """Helix angle (degrees) of fibres f relative to a circumferential
    direction and the apico-basal direction (diagnostic)."""
    return np.degrees(np.arctan2(np.sum(f * long_axis_dir, -1), np.sum(f * circ, -1)))
