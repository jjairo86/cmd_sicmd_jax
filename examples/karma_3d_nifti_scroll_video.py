"""Scroll waves on a NIfTI anatomy (monodomain Karma, LDRB fibres), and a video.

Same pipeline as ``karma_3d_nifti_video.py`` (NIfTI labels -> LDRB fibres ->
phase field -> ``TensorCMD``), with a protocol that initiates scroll waves
instead of a single focal beat.  It is the anatomical version of
``karma_3d_scroll.py``:

* S1: a planar front starts from an apical slab (tissue within
  ``--s1-depth`` of the apex along the long axis) and travels apex -> base.
* break (``--protocol reset``, default): when the S1 front reaches
  ``--break-at`` of the apex-base length, every point on one side of the cut
  plane (through the tissue centre, containing the long axis) is reset to
  rest (E = n = 0), as in ``karma_3d_scroll.py``.  The surviving half of the
  front has free ends that curl into scroll waves whose filaments run through
  the wall.  The ventricle wall is a closed ring, so the cut leaves two free
  ends and a counter-rotating pair (figure-of-eight re-entry) forms.
* or ``--protocol cross``: a cross-field S2 stimulus (E = 3) on one side of
  the cut plane, given when the S1 *waveback* passes ``--break-at``.  The S2
  front can only enter the recovered tissue on the apical side, and its edge
  at the refractory tail of S1 curls into scroll waves.

Resolution: give the mean spacing ``--h`` (Ni follows) or the number of
subintervals ``--ni`` (one value or x y z) and the points per subinterval
``--nc``.  The cross-fibre front of this Karma parameter set is only
sqrt(d_fibre / 4 * tau_e) ~ 1.2 units wide, so coarse grids give undershoots
and ripples behind the fronts.  On the synthetic heart at ``--scale 1.5``
(t = 400) the minimum of E in the tissue and the fraction of points with
spurious ripples were: h 2.5 / Nc 4: -0.28, 0.28 %; h 2.5 / Nc 8: -0.16,
0.08 %; h 1.8 / Nc 6 (default): -0.09, 0.01 %; h 1.25 / Nc 4: -0.06, 0 %
(5x the cost of the default).  The script warns when the grid is coarser than
1.6 front widths.

The cut-plane normal is ``--cut-normal`` (voxel-frame axes); by default it is
perpendicular to the long axis and to the LV -> RV direction (or to x without
an RV), so the plane runs through the septum and the lateral wall.

Stages (as in the other video scripts):

1. simulate: save E every ``--frame-every`` to ``--frames`` (.npz);
2. optional ``--xdmf``: tissue-only XDMF + HDF5 for ParaView;
3. render: the myocardium surface (phi = 1/2 isosurface) coloured by V,
   offscreen with PyVista, to MP4 or GIF.

    pip install -e .[nifti,video]

    # synthetic biventricular geometry
    python examples/karma_3d_nifti_scroll_video.py --t-end 1200 --out scroll.mp4

    # your segmentation (labels: LV pool, RV pool, LV myo, RV myo, base)
    python examples/karma_3d_nifti_scroll_video.py --nifti heart.nii.gz \\
        --myo 3 4 --lv 1 --rv 2 --base-label 5 --scale 2.5 --t-end 1500 --out heart_scroll.mp4

    # cross-field S1-S2 instead of the broken front
    python examples/karma_3d_nifti_scroll_video.py --protocol cross --out scroll_cross.mp4

    # choose the view interactively (rotate / zoom, then press q or close the
    # window); the camera is saved to cam.json
    python examples/karma_3d_nifti_scroll_video.py --render-only --frames scroll_frames.npz \\
        --pick-view --camera cam.json --orbit 0 --out picked.mp4

    # re-use the saved camera without a window; ParaView files too
    python examples/karma_3d_nifti_scroll_video.py --render-only --frames scroll_frames.npz \\
        --camera cam.json --orbit 0 --xdmf scroll.xdmf --out picked2.mp4

On a headless Linux machine without a display, VTK renders through EGL (GPU)
or OSMesa; install ``libegl1`` or ``libosmesa6`` if PyVista complains.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np


# --------------------------------------------------------------- simulate
def cut_normal(args, surf, spacing, u):
    """Unit normal of the cut plane, perpendicular to the long axis u."""
    if args.cut_normal is not None:
        m = np.asarray(args.cut_normal, float)
    else:
        if surf["rv_endo"] is not None and surf["rv_endo"].any():
            d = (np.argwhere(surf["rv_endo"]).mean(0) - np.argwhere(surf["lv_endo"]).mean(0)) * spacing
        else:
            d = np.array([1.0, 0.0, 0.0])
        m = np.cross(u, d)
    m = m - (m @ u) * u  # the plane must contain the long axis
    if np.linalg.norm(m) < 1e-8:
        raise ValueError("--cut-normal is parallel to the long axis")
    return m / np.linalg.norm(m)


def simulate(args):
    import jax
    import jax.numpy as jnp

    import cmdjax as cj
    from cmdjax import fibres as fb
    from cmdjax import nifti as nf
    from cmdjax.tensor_cmd import TensorCMD

    path = args.nifti
    if path is None:
        labels, sp = nf.synthetic_ventricles(h=1.5)
        path = Path(tempfile.mkdtemp()) / "synthetic_ventricles.nii.gz"
        nf.save_segmentation(path, labels, sp)
        print("wrote synthetic geometry to", path)
    seg = nf.load_segmentation(path, scale=args.scale)
    rv = None if args.rv == [-1] else args.rv
    long_axis = args.long_axis
    if long_axis is None and args.base_label is None:
        long_axis = (0.0, 0.0, 1.0)
    print(f"labels {np.unique(seg.labels).tolist()}  shape {seg.shape}  spacing {seg.spacing}")

    t0 = time.perf_counter()
    surf = fb.surfaces_from_labels(seg.labels, args.myo, args.lv, rv, args.base_label,
                                   long_axis, seg.spacing)
    F = fb.ldrb(surf["myo"], surf["lv_endo"], surf["epi"], surf["base"], surf["apex"],
                rv_endo=surf["rv_endo"], spacing=seg.spacing,
                alpha_endo=args.alpha[0], alpha_epi=args.alpha[1],
                beta_endo=args.beta[0], beta_epi=args.beta[1])
    print(f"LDRB fibres: {time.perf_counter() - t0:.1f}s")

    tissue = F.region
    width = args.width or 2.0 * args.h
    ni = None if args.ni is None else (args.ni * 3 if len(args.ni) == 1 else args.ni)
    if ni is not None and len(ni) != 3:
        raise SystemExit("--ni takes one value (all axes) or three (x y z)")
    grids = nf.grids_for_mask(tissue, seg.spacing, nc=args.nc, h=args.h, ni=ni, width=width)
    h_eff = [(g.b - g.a) / (g.np_ - 1) for g in grids]
    if ni is not None and args.width is None:  # interface width follows the actual spacing
        width = 2.0 * float(np.mean(h_eff))
        grids = nf.grids_for_mask(tissue, seg.spacing, nc=args.nc, h=args.h, ni=ni, width=width)
        h_eff = [(g.b - g.a) / (g.np_ - 1) for g in grids]
    print("Ni = " + " ".join(str(g.ni) for g in grids) + f", Nc = {args.nc}, mean spacing "
          + " ".join(f"{v:.2f}" for v in h_eff))
    phi = nf.phase_field_on_grid(tissue, seg.spacing, grids, width)
    d_s = args.d_sheet if args.d_sheet is not None else args.d_fibre / 4
    d_n = args.d_normal if args.d_normal is not None else args.d_fibre / 4
    D = fb.tensor_on_grid(fb.fibre_tensor(F.f, F.s, F.n, args.d_fibre, d_s, d_n),
                          tissue, seg.spacing, grids)
    del F

    model = cj.Karma(tau_e=5.0, tau_n=250.0, gamma=args.d_fibre, e_h=3.0, e_n=1.0,
                     e_star=1.5414, re=0.8, m=3.0, sigmoid_k=None)
    # the cross-fibre front is ~ sqrt(d_min tau_e) wide; much coarser grids give
    # undershoots and ripples behind the fronts (see the module docstring)
    front = float(np.sqrt(min(args.d_fibre, d_s, d_n) * 5.0))
    if max(h_eff) > 1.6 * front:
        print(f"warning: mean spacing {max(h_eff):.2f} > 1.6 x cross-fibre front width "
              f"{front:.2f}: expect oscillations; refine with a smaller --h or a larger --ni")
    dt_max = TensorCMD(grids, model, 1.0, D, phi=phi).max_stable_dt()
    dt = args.dt or min(dt_max, 0.05)
    sim = TensorCMD(grids, model, dt, D, phi=phi)
    print(f"device={jax.devices()[0]}  grid={'x'.join(str(g.np_) for g in grids)} "
          f"({np.prod(sim.shape) / 1e6:.2f}M pts)  dt={dt:.4g} (limit ~{dt_max:.4g})  w={width:.3g}")

    # long-axis coordinate s (0 at the apex, 1 at the base) and the cut plane
    sp = np.asarray(seg.spacing)
    u = np.asarray(surf["long_axis"], float)
    u /= np.linalg.norm(u)
    m = cut_normal(args, surf, sp, u)
    X, Y, Z = (np.asarray(c) for c in sim.coords())
    mask = np.asarray(sim.mask) > 0
    s_raw = X * u[0] + Y * u[1] + Z * u[2]
    s_lo, s_hi = s_raw[mask].min(), s_raw[mask].max()
    s = (s_raw - s_lo) / (s_hi - s_lo)
    centre = np.array([X[mask].mean(), Y[mask].mean(), Z[mask].mean()])
    side = ((X - centre[0]) * m[0] + (Y - centre[1]) * m[1] + (Z - centre[2]) * m[2]) >= 0
    if args.cut_flip:
        side = ~side
    print(f"long axis {np.round(u, 3).tolist()}, length {s_hi - s_lo:.0f}; "
          f"cut normal {np.round(m, 3).tolist()}; protocol {args.protocol}, "
          f"break at s = {args.break_at:g}")

    slab = s * (s_hi - s_lo) < args.s1_depth
    state = (jnp.asarray(np.where(slab & mask, 3.0, 0.0)), jnp.asarray(np.where(mask, 0.5, 0.0)))
    side_j = jnp.asarray(side & mask)
    s_tis = np.where(mask, s, np.nan)

    times = np.arange(0.0, args.t_end + 1e-9, args.frame_every)
    frames = [np.asarray(state[0], np.float16)]
    t_break = None
    seen_front = False
    t_now, t0 = 0.0, time.perf_counter()
    for k, t in enumerate(times[1:], 1):
        state, _ = sim.run(state, t - t_now)
        t_now = t
        if t_break is None:
            excited = (np.asarray(state[0]) > 1.0) & mask
            if excited.any():
                ex = s_tis[excited]
                front, back = np.nanmax(ex), np.nanmin(ex)
                seen_front = True
            else:
                front = back = np.inf if seen_front else -np.inf
            pos = front if args.protocol == "reset" else back
            if pos >= args.break_at:
                if args.protocol == "reset":
                    state = tuple(jnp.where(side_j, 0.0, v) for v in state)
                else:
                    state = (jnp.where(side_j, 3.0, state[0]), state[1])
                t_break = t
                print(f"  {args.protocol} at t = {t:g} (S1 {'front' if args.protocol == 'reset' else 'waveback'}"
                      f" at s = {min(pos, 1.0):.2f})", flush=True)
        frames.append(np.asarray(state[0], np.float16))
        if k % max(1, len(times) // 10) == 0:
            el = time.perf_counter() - t0
            print(f"  t = {t:7.1f}  ({el:.0f}s, E max {float(jnp.max(state[0])):.2f})", flush=True)
    wall = time.perf_counter() - t0
    print(f"{int(round(t_now / dt))} steps in {wall:.1f}s")
    if t_break is None:
        print("warning: the break was never applied; increase --t-end or lower --break-at")
    alive = float(jnp.max(jnp.where(mask, state[0], 0.0)))
    print(f"final E max in tissue {alive:.2f} ({'activity persists' if alive > 1.0 else 'activity died out'})")

    np.savez_compressed(args.frames, x=grids[0].x_interior, y=grids[1].x_interior,
                        z=grids[2].x_interior, phi=phi.astype(np.float32),
                        E=np.stack(frames), t=times, dt=dt, D=D.astype(np.float32),
                        t_break=np.nan if t_break is None else t_break,
                        affine=seg.affine, spacing=np.asarray(seg.spacing), scale=seg.scale)
    print("saved frames to", args.frames)


# --------------------------------------------------------------- export
def export_xdmf(args):
    from cmdjax.export import principal_direction, write_xdmf
    from cmdjax.nifti import Segmentation

    data = np.load(args.frames)
    phi = data["phi"]
    static = {}
    if "D" in data:
        D = data["D"].astype(np.float64)
        static["fibre"] = np.moveaxis(principal_direction(D.reshape(6, -1)), -1, 0).reshape(
            (3,) + phi.shape)
        static["D"] = D
    transform = None
    if args.xdmf_world:
        seg = Segmentation(np.zeros((1, 1, 1), np.int32), tuple(data["spacing"]),
                           data["affine"], float(data["scale"]))
        transform = seg.to_world
    out = write_xdmf(args.xdmf, data["x"], data["y"], data["z"], phi, frames=data["E"],
                     times=data["t"], static=static, threshold=args.xdmf_threshold,
                     transform=transform)
    print(f"wrote {out} and {out.with_suffix('.h5')} (open the .xdmf in ParaView)")


# --------------------------------------------------------------- camera
def camera_to_dict(cam):
    """Plain-JSON description of a VTK camera (enough to restore it exactly)."""
    return dict(position=list(cam.position), focal_point=list(cam.focal_point),
                view_up=list(cam.up), view_angle=float(cam.view_angle),
                parallel_projection=bool(cam.parallel_projection),
                parallel_scale=float(cam.parallel_scale))


def apply_camera(cam, d):
    cam.position = d["position"]
    cam.focal_point = d["focal_point"]
    cam.up = d["view_up"]
    cam.view_angle = d.get("view_angle", cam.view_angle)
    cam.parallel_projection = d.get("parallel_projection", False)
    if "parallel_scale" in d:
        cam.parallel_scale = d["parallel_scale"]


def pick_camera(args, mesh, scalars, cmap, clim, window_size):
    """Open an interactive window; return the camera when the user closes it."""
    import pyvista as pv

    pl = pv.Plotter(window_size=window_size, title="Choose the view, then press q")
    pl.set_background(args.background)
    pl.add_mesh(mesh, scalars=scalars, cmap=cmap, clim=clim, smooth_shading=True,
                specular=0.3, show_scalar_bar=False)
    pl.add_text("rotate / zoom / pan, then press q (or close) to render",
                position="upper_edge", font_size=10, color=args.text_color)
    pl.add_axes(color=args.text_color)
    pl.camera_position = args.view
    pl.camera.elevation = args.elevation
    pl.camera.zoom(args.zoom)
    pl.show(auto_close=False)
    cam = camera_to_dict(pl.camera)
    pl.close()
    return cam


# --------------------------------------------------------------- render
def render(args):
    import pyvista as pv

    data = np.load(args.frames)
    x, y, z, phi, E, t = data["x"], data["y"], data["z"], data["phi"], data["E"], data["t"]
    t_break = float(data["t_break"]) if "t_break" in data else np.nan
    grid = pv.RectilinearGrid(x, y, z)
    grid.point_data["phi"] = phi.ravel(order="F")  # VTK point order: x fastest
    surf = grid.contour([0.5], scalars="phi").triangulate().clean()
    if args.clip is not None:
        normal = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[args.clip]
        surf = surf.clip(normal=normal, origin=surf.center, invert=not args.clip_flip)
    if args.smooth_surface > 0:
        surf = surf.smooth_taubin(n_iter=args.smooth_surface, pass_band=0.1)
    surf = surf.compute_normals(auto_orient_normals=True)
    pts = np.asarray(surf.points)
    print(f"surface: {surf.n_points} points, {surf.n_cells} triangles; {len(t)} frames")

    # trilinear weights of the surface points, computed once for all frames
    idx, wts = [], []
    for c, ax in zip(pts.T, (x, y, z)):
        i = np.clip(np.searchsorted(ax, c) - 1, 0, len(ax) - 2)
        f = np.clip((c - ax[i]) / (ax[i + 1] - ax[i]), 0.0, 1.0)
        idx.append(i)
        wts.append(f)
    corners = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wgt = ((wts[0] if dx else 1 - wts[0]) * (wts[1] if dy else 1 - wts[1])
                       * (wts[2] if dz else 1 - wts[2]))
                corners.append(((idx[0] + dx, idx[1] + dy, idx[2] + dz), wgt))

    def sample(frame):
        frame = np.asarray(frame, np.float32)
        return sum(w_ * frame[ijk] for ijk, w_ in corners)

    surf.point_data["V"] = sample(E[0])
    w, h = args.resolution
    cam = None
    if args.pick_view:
        preview = surf.copy()  # a late frame, so the scroll waves are visible while choosing
        preview.point_data["V"] = sample(E[(3 * len(t)) // 4])
        cam = pick_camera(args, preview, "V", args.cmap, (0.0, args.vmax), (w, h))
        if args.camera:
            Path(args.camera).write_text(json.dumps(cam, indent=2))
            print("saved camera to", args.camera)
    elif args.camera:
        cam = json.loads(Path(args.camera).read_text())
        print("loaded camera from", args.camera)

    pl = pv.Plotter(off_screen=True, window_size=(w, h))
    pl.set_background(args.background)
    pl.add_mesh(surf, scalars="V", cmap=args.cmap, clim=(0.0, args.vmax), smooth_shading=True,
                specular=0.3, scalar_bar_args=dict(title="V", vertical=True, position_x=0.88,
                                                   position_y=0.25, height=0.5, fmt="%.1f",
                                                   color=args.text_color))
    pl.add_text(args.title, position="upper_edge", font_size=12, color=args.text_color)
    label = pl.add_text("", position="lower_left", font_size=12, color=args.text_color)
    if cam is not None:
        apply_camera(pl.camera, cam)
        pl.reset_camera_clipping_range()
    else:
        pl.camera_position = args.view
        pl.camera.elevation = args.elevation
        pl.camera.zoom(args.zoom)

    out = Path(args.out)
    if out.suffix.lower() == ".gif":
        pl.open_gif(str(out), fps=args.fps)
    else:
        pl.open_movie(str(out), framerate=args.fps, quality=8)
    orbit = args.orbit / max(1, len(t) - 1)
    t0 = time.perf_counter()
    for k in range(len(t)):
        surf.point_data["V"] = sample(E[k])
        tag = "  (S1)" if not np.isfinite(t_break) or t[k] < t_break else ""
        label.SetText(0, f"t = {t[k]:.0f}{tag}")
        pl.write_frame()
        if orbit:
            pl.camera.azimuth += orbit
    pl.close()
    print(f"wrote {out} ({len(t)} frames, {time.perf_counter() - t0:.1f}s)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("geometry and fibres")
    g.add_argument("--nifti", default=None, help="label file; default: synthetic ventricles")
    g.add_argument("--myo", type=int, nargs="+", default=[3], help="myocardium label(s)")
    g.add_argument("--lv", type=int, nargs="+", default=[1])
    g.add_argument("--rv", type=int, nargs="+", default=[2], help="-1 for no RV")
    g.add_argument("--base-label", type=int, nargs="+", default=None)
    g.add_argument("--long-axis", type=float, nargs=3, default=None,
                   help="apex->base direction in array axes (if no --base-label)")
    g.add_argument("--scale", type=float, default=2.5, help="file units -> model units")
    g.add_argument("--alpha", type=float, nargs=2, default=[60.0, -60.0])
    g.add_argument("--beta", type=float, nargs=2, default=[0.0, 0.0])
    s = p.add_argument_group("simulation")
    s.add_argument("--h", type=float, default=1.8,
                   help="target mean grid spacing (model units); sets Ni unless --ni is given")
    s.add_argument("--ni", type=int, nargs="+", default=None,
                   help="subintervals per axis: one value for all axes or three (x y z); overrides --h")
    s.add_argument("--nc", type=int, default=6, help="Chebyshev points per subinterval (>= 4)")
    s.add_argument("--width", type=float, default=None, help="phase-field width (default 2 x mean spacing)")
    s.add_argument("--d-fibre", type=float, default=1.171)
    s.add_argument("--d-sheet", type=float, default=None)
    s.add_argument("--d-normal", type=float, default=None)
    s.add_argument("--dt", type=float, default=None)
    s.add_argument("--t-end", type=float, default=1200.0)
    s.add_argument("--frame-every", type=float, default=4.0, help="time between frames")
    s.add_argument("--frames", default="scroll_frames.npz", help="frames file (written / read)")
    s.add_argument("--render-only", action="store_true", help="skip the simulation")
    q = p.add_argument_group("scroll-wave protocol")
    q.add_argument("--protocol", choices=["reset", "cross"], default="reset",
                   help="reset: broken front (S1 front + reset half); cross: cross-field S2")
    q.add_argument("--s1-depth", type=float, default=10.0,
                   help="S1 slab thickness from the apex along the long axis (model units)")
    q.add_argument("--break-at", type=float, default=0.5,
                   help="apex-base fraction the S1 front (reset) or waveback (cross) must reach")
    q.add_argument("--cut-normal", type=float, nargs=3, default=None,
                   help="cut-plane normal in voxel-frame axes (projected normal to the long axis)")
    q.add_argument("--cut-flip", action="store_true", help="act on the other side of the cut")
    x = p.add_argument_group("ParaView export")
    x.add_argument("--xdmf", default=None, help="also write tissue-only XDMF+HDF5 (e.g. scroll.xdmf)")
    x.add_argument("--xdmf-threshold", type=float, default=0.5, help="keep cells with mean phi >= this")
    x.add_argument("--xdmf-world", action="store_true",
                   help="write scanner coordinates (NIfTI affine, file units) instead of model units")
    x.add_argument("--no-video", action="store_true", help="skip the rendering")
    r = p.add_argument_group("rendering")
    r.add_argument("--out", default="scroll.mp4", help=".mp4 or .gif")
    r.add_argument("--fps", type=int, default=24)
    r.add_argument("--resolution", type=int, nargs=2, default=[1280, 960])
    r.add_argument("--view", default="xz", help="initial camera: xy, xz, yz, iso")
    r.add_argument("--elevation", type=float, default=20.0)
    r.add_argument("--zoom", type=float, default=1.1)
    r.add_argument("--pick-view", action="store_true",
                   help="choose the camera in an interactive window before rendering "
                        "(starts from --view/--elevation/--zoom; press q to accept)")
    r.add_argument("--camera", default=None,
                   help="camera JSON: written after --pick-view, otherwise read and used "
                        "instead of --view/--elevation/--zoom")
    r.add_argument("--orbit", type=float, default=180.0, help="total camera rotation (deg)")
    r.add_argument("--clip", choices=list("xyz"), default=None, help="cut-away plane normal")
    r.add_argument("--clip-flip", action="store_true", help="keep the other half")
    r.add_argument("--smooth-surface", type=int, default=20, help="Taubin iterations (0: off)")
    r.add_argument("--cmap", default="jet", help="colour map for V")
    r.add_argument("--vmax", type=float, default=3.0)
    r.add_argument("--title", default="Karma monodomain: scroll waves, transmembrane voltage V")
    r.add_argument("--background", default="#1e1e1e")
    r.add_argument("--text-color", default="white")
    args = p.parse_args()

    if not args.render_only:
        simulate(args)
    if args.xdmf:
        export_xdmf(args)
    if not args.no_video:
        render(args)


if __name__ == "__main__":
    main()
