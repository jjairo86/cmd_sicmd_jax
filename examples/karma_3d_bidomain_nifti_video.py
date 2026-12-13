"""Video of a Karma wave on a NIfTI anatomy with the full bidomain model:
transmembrane voltage V on the left, extracellular potential phi_e on the right.

Same pipeline as ``karma_3d_nifti_video.py`` (NIfTI labels -> LDRB fibres ->
phase field), but with two conductivity tensors built from the same fibre
frame and :class:`cmdjax.bidomain.Bidomain` instead of ``TensorCMD``:

1. simulate: save V and phi_e every ``--frame-every`` time units to
   ``--frames`` (.npz);
2. render: the myocardium surface (phi = 1/2 isosurface) twice, side by side
   with linked cameras: V with the ``jet`` colour map (left) and phi_e with a
   diverging map symmetric about 0 (right, ``coolwarm`` by default), written
   to MP4 or GIF.

Conductivities (``--sigma-i``, ``--sigma-e``: fibre, sheet, normal) are
given in mS/cm and scaled so that the monodomain-equivalent diffusivity
along the fibres, s_il s_el / (s_il + s_el), equals the Karma ``--d-fibre``.
The defaults (i: 1.74, 0.40, 0.40; e: 6.25, 2.36, 2.36) have unequal
anisotropy ratios (4.35 and 2.65) and give a transverse monodomain-equivalent
diffusivity of d_fibre / 4, as in the monodomain example, so the same grid
spacing resolves the fronts.

The heart sits in a conducting bath (``--bath``, mS/cm, default 20, about
Tyrode's solution): phi_e is then defined everywhere in the box and the
elliptic solve is cheap.  ``--insulated`` uses an isolated heart instead
(no current leaves the tissue); it is physically the monodomain-like setting
but 10-20x more expensive per step with the current preconditioner (see
docs/bidomain/bidomain.pdf, "Limitation").

    pip install -e .[nifti,video]

    # synthetic biventricular geometry
    python examples/karma_3d_bidomain_nifti_video.py --t-end 300 --out bidomain_heart.mp4

    # your segmentation (labels: LV pool, RV pool, LV myo, RV myo, base)
    python examples/karma_3d_bidomain_nifti_video.py --nifti heart.nii.gz \\
        --myo 3 4 --lv 1 --rv 2 --base-label 5 --scale 2.5 --t-end 400 --out heart_bd.mp4

    # re-render only (different view / clip / colour maps)
    python examples/karma_3d_bidomain_nifti_video.py --render-only \\
        --frames bidomain_frames.npz --clip y --ue-cmap RdBu_r --out cut.mp4

    # choose the view interactively (rotate / zoom, then press q or close the
    # window); the camera is used for both panels and saved to cam.json
    python examples/karma_3d_bidomain_nifti_video.py --render-only --pick-view \\
        --camera cam.json --orbit 0 --out picked.mp4

    # re-use the saved camera without opening a window
    python examples/karma_3d_bidomain_nifti_video.py --render-only --camera cam.json \\
        --orbit 0 --out picked2.mp4

The stimulus is a ball of ``--stim-radius`` at the apex or at ``--stim-point``;
``--s2-time`` resets half the tissue for re-entry, as in the monodomain script.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np


# --------------------------------------------------------------- simulate
def simulate(args):
    import jax
    import jax.numpy as jnp

    import cmdjax as cj
    from cmdjax import fibres as fb
    from cmdjax import nifti as nf
    from cmdjax.bidomain import Bidomain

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
    grids = nf.grids_for_mask(tissue, seg.spacing, nc=args.nc, h=args.h, width=width)
    phi = nf.phase_field_on_grid(tissue, seg.spacing, grids, width)
    il, isn, inn = args.sigma_i
    el, es, en = args.sigma_e
    scale = args.d_fibre / (il * el / (il + el))  # mS/cm -> model diffusivity units
    s_i = fb.tensor_on_grid(fb.fibre_tensor(F.f, F.s, F.n, il * scale, isn * scale, inn * scale),
                            tissue, seg.spacing, grids)
    s_e = fb.tensor_on_grid(fb.fibre_tensor(F.f, F.s, F.n, el * scale, es * scale, en * scale),
                            tissue, seg.spacing, grids)
    del F
    bath = None if args.insulated else args.bath * scale

    model = cj.Karma(tau_e=5.0, tau_n=250.0, gamma=args.d_fibre, e_h=3.0, e_n=1.0,
                     e_star=1.5414, re=0.8, m=3.0, sigmoid_k=None)
    sim = Bidomain(grids, model, args.dt, s_i, s_e, phi=phi, sigma_bath=bath,
                   scheme=args.scheme, parabolic="implicit", tol=args.tol)
    dt = args.dt
    print(f"device={jax.devices()[0]}  grid={'x'.join(str(g.np_) for g in grids)} "
          f"({np.prod(sim.shape) / 1e6:.2f}M pts)  dt={dt:.4g}  w={width:.3g}  "
          f"scheme={args.scheme}  {'insulated' if bath is None else f'bath={args.bath:g} mS/cm'}")

    X, Y, Z = sim.coords()
    mask = np.asarray(sim.mask) > 0
    if args.stim_point is not None:
        c = np.asarray(args.stim_point, float)
    else:
        c = np.argwhere(surf["apex"]).mean(0) * np.asarray(seg.spacing)
    near = (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 < args.stim_radius**2
    state = sim.initial_state(np.where(near & mask, 3.0, 0.0), np.where(mask, 0.5, 0.0))

    times = np.arange(0.0, args.t_end + 1e-9, args.frame_every)
    frames = [np.asarray(state[0], np.float16)]
    frames_ue = [np.asarray(state[-1], np.float32)]
    s2_done = args.s2_time is None
    t_now, t0 = 0.0, time.perf_counter()
    for k, t in enumerate(times[1:], 1):
        if not s2_done and t >= args.s2_time:
            state, _ = sim.run(state, args.s2_time - t_now)
            t_now = args.s2_time
            ax = "xyz".index(args.s2_axis)
            coord = (X, Y, Z)[ax]
            half = jnp.asarray(coord >= coord[mask].mean())
            state = tuple(jnp.where(half, 0.0, s) for s in state[:-1]) + (state[-1],)
            s2_done = True
        state, _ = sim.run(state, t - t_now)
        t_now = t
        frames.append(np.asarray(state[0], np.float16))
        frames_ue.append(np.asarray(state[-1], np.float32))
        if k % max(1, len(times) // 10) == 0:
            print(f"  t = {t:7.1f}  ({time.perf_counter() - t0:.0f}s, "
                  f"V max {float(jnp.max(state[0])):.2f})", flush=True)
    wall = time.perf_counter() - t0
    print(f"{int(round(t_now / dt))} steps in {wall:.1f}s")

    np.savez_compressed(args.frames, x=grids[0].x_interior, y=grids[1].x_interior,
                        z=grids[2].x_interior, phi=phi.astype(np.float32),
                        E=np.stack(frames), UE=np.stack(frames_ue), t=times, dt=dt,
                        sigma_i=s_i.astype(np.float32), sigma_e=s_e.astype(np.float32),
                        affine=seg.affine, spacing=np.asarray(seg.spacing), scale=seg.scale)
    print("saved frames to", args.frames)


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

    ue_all = data["UE"]
    lim = args.ue_lim
    if lim is None:  # symmetric, fixed over the movie: 99.5th percentile of |phi_e| on the surface
        lim = float(np.percentile(np.abs(np.stack([sample(u) for u in ue_all[::max(1, len(t) // 40)]])),
                                  99.5)) or 1.0
    s_v, s_u = surf.copy(), surf.copy()
    s_v.point_data["V"] = sample(E[0])
    s_u.point_data["phi_e"] = sample(ue_all[0])
    w, h = args.resolution
    cam = None
    if args.pick_view:  # same aspect as one panel, so the framing matches the video
        preview = surf.copy()  # a mid-movie frame, so the wave is visible while choosing
        preview.point_data["V"] = sample(E[len(t) // 2])
        cam = pick_camera(args, preview, "V", args.cmap, (0.0, args.vmax), (max(1, w // 2), h))
        if args.camera:
            Path(args.camera).write_text(json.dumps(cam, indent=2))
            print("saved camera to", args.camera)
    elif args.camera:
        cam = json.loads(Path(args.camera).read_text())
        print("loaded camera from", args.camera)
    pl = pv.Plotter(off_screen=True, window_size=(w, h), shape=(1, 2), border=False)
    pl.set_background(args.background)
    bar = dict(vertical=True, position_x=0.86, position_y=0.2, height=0.6, color=args.text_color,
               title_font_size=18, label_font_size=14, fmt="%.2f")
    pl.subplot(0, 0)
    pl.add_mesh(s_v, scalars="V", cmap=args.cmap, clim=(0.0, args.vmax), smooth_shading=True,
                specular=0.3, scalar_bar_args=dict(title="V", **bar))
    pl.add_text("transmembrane voltage V", position="upper_edge", font_size=12,
                color=args.text_color)
    label = pl.add_text("", position="lower_left", font_size=12, color=args.text_color)
    pl.subplot(0, 1)
    pl.add_mesh(s_u, scalars="phi_e", cmap=args.ue_cmap, clim=(-lim, lim), smooth_shading=True,
                specular=0.3, scalar_bar_args=dict(title="phi_e", **bar))
    pl.add_text("extracellular potential phi_e", position="upper_edge", font_size=12,
                color=args.text_color)
    pl.link_views()
    pl.subplot(0, 0)
    if cam is not None:  # linked views: both panels share this camera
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
        s_v.point_data["V"] = sample(E[k])
        s_u.point_data["phi_e"] = sample(ue_all[k])
        label.SetText(0, f"t = {t[k]:.0f}")
        pl.write_frame()
        if orbit:
            pl.camera.azimuth += orbit
    pl.close()
    print(f"wrote {out} ({len(t)} frames, phi_e colour range +-{lim:.3g}, "
          f"{time.perf_counter() - t0:.1f}s)")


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
    s.add_argument("--h", type=float, default=2.5, help="mean grid spacing (model units)")
    s.add_argument("--nc", type=int, default=4)
    s.add_argument("--width", type=float, default=None, help="phase-field width (default 2 h)")
    s.add_argument("--d-fibre", type=float, default=1.171,
                   help="monodomain-equivalent diffusivity along the fibres")
    s.add_argument("--sigma-i", type=float, nargs=3, default=[1.74, 0.40, 0.40],
                   help="intracellular fibre, sheet, normal conductivities (mS/cm)")
    s.add_argument("--sigma-e", type=float, nargs=3, default=[6.25, 2.36, 2.36],
                   help="extracellular fibre, sheet, normal conductivities (mS/cm)")
    s.add_argument("--bath", type=float, default=20.0, help="bath conductivity (mS/cm)")
    s.add_argument("--insulated", action="store_true", help="isolated heart, no bath (slow)")
    s.add_argument("--scheme", choices=["decoupled", "coupled"], default="decoupled")
    s.add_argument("--tol", type=float, default=1e-6, help="GMRES relative tolerance")
    s.add_argument("--dt", type=float, default=0.25)
    s.add_argument("--t-end", type=float, default=400.0)
    s.add_argument("--frame-every", type=float, default=2.0, help="time between frames")
    s.add_argument("--stim-point", type=float, nargs=3, default=None)
    s.add_argument("--stim-radius", type=float, default=15.0)
    s.add_argument("--s2-time", type=float, default=None, help="reset half the tissue at this time")
    s.add_argument("--s2-axis", choices=list("xyz"), default="y")
    s.add_argument("--frames", default="bidomain_frames.npz",
                   help="frames file (written / read)")
    s.add_argument("--render-only", action="store_true", help="skip the simulation")
    x = p.add_argument_group("output")
    x.add_argument("--no-video", action="store_true", help="skip the rendering")
    r = p.add_argument_group("rendering")
    r.add_argument("--out", default="bidomain_heart.mp4", help=".mp4 or .gif")
    r.add_argument("--fps", type=int, default=24)
    r.add_argument("--resolution", type=int, nargs=2, default=[1600, 760])
    r.add_argument("--view", default="xz", help="initial camera: xy, xz, yz, iso")
    r.add_argument("--elevation", type=float, default=20.0)
    r.add_argument("--zoom", type=float, default=1.1)
    r.add_argument("--pick-view", action="store_true",
                   help="choose the camera in an interactive window before rendering "
                        "(starts from --view/--elevation/--zoom; press q to accept)")
    r.add_argument("--camera", default=None,
                   help="camera JSON: written after --pick-view, otherwise read and used "
                        "instead of --view/--elevation/--zoom")
    r.add_argument("--orbit", type=float, default=90.0, help="total camera rotation (deg)")
    r.add_argument("--clip", choices=list("xyz"), default=None, help="cut-away plane normal")
    r.add_argument("--clip-flip", action="store_true", help="keep the other half")
    r.add_argument("--smooth-surface", type=int, default=20, help="Taubin iterations (0: off)")
    r.add_argument("--cmap", default="jet", help="colour map for V")
    r.add_argument("--vmax", type=float, default=3.0)
    r.add_argument("--ue-cmap", default="coolwarm", help="diverging colour map for phi_e")
    r.add_argument("--ue-lim", type=float, default=None,
                   help="phi_e colour range +-lim (default: 99.5th percentile)")
    r.add_argument("--background", default="#1e1e1e")
    r.add_argument("--text-color", default="white")
    args = p.parse_args()

    if not args.render_only:
        simulate(args)
    if not args.no_video:
        render(args)


if __name__ == "__main__":
    main()
