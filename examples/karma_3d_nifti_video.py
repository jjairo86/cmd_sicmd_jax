"""Video of a Karma wave propagating on an anatomy from a NIfTI segmentation.

Two stages, so you can re-render without re-simulating:

1. simulate: NIfTI labels -> LDRB fibres + phase field -> TensorCMD (CMD,
   explicit) and save E every ``--frame-every`` time units to ``--frames``
   (an .npz file);
2. optional ``--xdmf``: tissue-only XDMF + HDF5 for ParaView
   (:mod:`cmdjax.export`): E as a time series, phi, fibre direction and D;
3. render: the myocardium surface (phi = 1/2 isosurface) coloured by E,
   rendered offscreen with PyVista with a slowly orbiting camera and an optional
   cut-away plane, written to MP4 (H.264 via imageio-ffmpeg) or GIF.

    pip install -e .[nifti,video]          # or: uv pip install -e ".[nifti,video]"

    # synthetic biventricular geometry, quick look
    python examples/karma_3d_nifti_video.py --t-end 300 --out wave.mp4

    # your segmentation (labels: LV pool, RV pool, LV myo, RV myo, base)
    python examples/karma_3d_nifti_video.py --nifti heart.nii.gz \\
        --myo 3 4 --lv 1 --rv 2 --base-label 5 --scale 2.5 --t-end 600 --out heart.mp4

    # ParaView files only (tissue mesh, E time series, phi, fibres, D)
    python examples/karma_3d_nifti_video.py --render-only --frames wave_frames.npz \\
        --xdmf heart.xdmf --no-video

    # re-render only (different view / clip / fps), no simulation
    python examples/karma_3d_nifti_video.py --render-only --frames wave_frames.npz \\
        --clip y --out wave_cut.mp4

The stimulus is a ball of ``--stim-radius`` at the apex, or at
``--stim-point`` (model units, voxel frame).  ``--s2-time`` adds a second
stimulus that resets half of the tissue (cut by the plane through the centre
normal to ``--s2-axis``) to rest, the broken-front protocol for re-entry.

On a headless Linux machine without a display, VTK renders through EGL (GPU)
or OSMesa; install ``libegl1`` or ``libosmesa6`` if PyVista complains.
"""
from __future__ import annotations

import argparse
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
    grids = nf.grids_for_mask(tissue, seg.spacing, nc=args.nc, h=args.h, width=width)
    phi = nf.phase_field_on_grid(tissue, seg.spacing, grids, width)
    d_s = args.d_sheet if args.d_sheet is not None else args.d_fibre / 4
    d_n = args.d_normal if args.d_normal is not None else args.d_fibre / 4
    D = fb.tensor_on_grid(fb.fibre_tensor(F.f, F.s, F.n, args.d_fibre, d_s, d_n),
                          tissue, seg.spacing, grids)
    del F

    model = cj.Karma(tau_e=5.0, tau_n=250.0, gamma=args.d_fibre, e_h=3.0, e_n=1.0,
                     e_star=1.5414, re=0.8, m=3.0, sigmoid_k=None)
    dt_max = TensorCMD(grids, model, 1.0, D, phi=phi).max_stable_dt()
    dt = args.dt or min(dt_max, 0.05)
    sim = TensorCMD(grids, model, dt, D, phi=phi)
    print(f"device={jax.devices()[0]}  grid={'x'.join(str(g.np_) for g in grids)} "
          f"({np.prod(sim.shape) / 1e6:.2f}M pts)  dt={dt:.4g} (limit ~{dt_max:.4g})  w={width:.3g}")

    X, Y, Z = sim.coords()
    mask = np.asarray(sim.mask) > 0
    if args.stim_point is not None:
        c = np.asarray(args.stim_point, float)
    else:
        c = np.argwhere(surf["apex"]).mean(0) * np.asarray(seg.spacing)
    near = (X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2 < args.stim_radius**2
    state = (jnp.asarray(np.where(near & mask, 3.0, 0.0)), jnp.asarray(np.where(mask, 0.5, 0.0)))

    times = np.arange(0.0, args.t_end + 1e-9, args.frame_every)
    frames = [np.asarray(state[0], np.float16)]
    s2_done = args.s2_time is None
    t_now, t0 = 0.0, time.perf_counter()
    for k, t in enumerate(times[1:], 1):
        if not s2_done and t >= args.s2_time:
            state, _ = sim.run(state, args.s2_time - t_now)
            t_now = args.s2_time
            ax = "xyz".index(args.s2_axis)
            coord = (X, Y, Z)[ax]
            half = jnp.asarray(coord >= coord[mask].mean())
            state = tuple(jnp.where(half, 0.0, s) for s in state)
            s2_done = True
        state, _ = sim.run(state, t - t_now)
        t_now = t
        frames.append(np.asarray(state[0], np.float16))
        if k % max(1, len(times) // 10) == 0:
            el = time.perf_counter() - t0
            print(f"  t = {t:7.1f}  ({el:.0f}s, E max {float(jnp.max(state[0])):.2f})", flush=True)
    wall = time.perf_counter() - t0
    print(f"{int(round(t_now / dt))} steps in {wall:.1f}s")

    np.savez_compressed(args.frames, x=grids[0].x_interior, y=grids[1].x_interior,
                        z=grids[2].x_interior, phi=phi.astype(np.float32),
                        E=np.stack(frames), t=times, dt=dt, D=D.astype(np.float32),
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

    surf.point_data["E"] = sample(E[0])
    w, h = args.resolution
    pl = pv.Plotter(off_screen=True, window_size=(w, h))
    pl.set_background(args.background)
    pl.add_mesh(surf, scalars="E", cmap=args.cmap, clim=(0.0, args.vmax), smooth_shading=True,
                specular=0.3, scalar_bar_args=dict(title="E", vertical=True, position_x=0.88,
                                                   position_y=0.25, height=0.5,
                                                   color=args.text_color))
    label = pl.add_text("", position="upper_left", font_size=14,
                        color=args.text_color)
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
        surf.point_data["E"] = sample(E[k])
        label.SetText(2, f"t = {t[k]:.0f}")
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
    s.add_argument("--h", type=float, default=2.5, help="mean grid spacing (model units)")
    s.add_argument("--nc", type=int, default=4)
    s.add_argument("--width", type=float, default=None, help="phase-field width (default 2 h)")
    s.add_argument("--d-fibre", type=float, default=1.171)
    s.add_argument("--d-sheet", type=float, default=None)
    s.add_argument("--d-normal", type=float, default=None)
    s.add_argument("--dt", type=float, default=None)
    s.add_argument("--t-end", type=float, default=400.0)
    s.add_argument("--frame-every", type=float, default=2.0, help="time between frames")
    s.add_argument("--stim-point", type=float, nargs=3, default=None)
    s.add_argument("--stim-radius", type=float, default=15.0)
    s.add_argument("--s2-time", type=float, default=None, help="reset half the tissue at this time")
    s.add_argument("--s2-axis", choices=list("xyz"), default="y")
    s.add_argument("--frames", default="wave_frames.npz", help="frames file (written / read)")
    s.add_argument("--render-only", action="store_true", help="skip the simulation")
    x = p.add_argument_group("ParaView export")
    x.add_argument("--xdmf", default=None, help="also write tissue-only XDMF+HDF5 (e.g. heart.xdmf)")
    x.add_argument("--xdmf-threshold", type=float, default=0.5, help="keep cells with mean phi >= this")
    x.add_argument("--xdmf-world", action="store_true",
                   help="write scanner coordinates (NIfTI affine, file units) instead of model units")
    x.add_argument("--no-video", action="store_true", help="skip the rendering")
    r = p.add_argument_group("rendering")
    r.add_argument("--out", default="wave.mp4", help=".mp4 or .gif")
    r.add_argument("--fps", type=int, default=24)
    r.add_argument("--resolution", type=int, nargs=2, default=[1280, 960])
    r.add_argument("--view", default="xz", help="initial camera: xy, xz, yz, iso")
    r.add_argument("--elevation", type=float, default=20.0)
    r.add_argument("--zoom", type=float, default=1.1)
    r.add_argument("--orbit", type=float, default=90.0, help="total camera rotation (deg)")
    r.add_argument("--clip", choices=list("xyz"), default=None, help="cut-away plane normal")
    r.add_argument("--clip-flip", action="store_true", help="keep the other half")
    r.add_argument("--smooth-surface", type=int, default=20, help="Taubin iterations (0: off)")
    r.add_argument("--cmap", default="turbo")
    r.add_argument("--vmax", type=float, default=3.0)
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
