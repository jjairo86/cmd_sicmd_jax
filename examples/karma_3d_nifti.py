"""Karma model on an anatomy from a NIfTI segmentation, with rule-based
(LDRB) fibres and a phase field, solved with explicit CMD (TensorCMD).

Pipeline:
  1. read the label volume (nibabel), keep voxel size and affine;
  2. LDRB fibres (Bayer et al. 2012) on the voxel grid -> tensor D(x);
  3. signed distance of the myocardium -> phase field phi on the Chebyshev
     multidomain grid, D interpolated component-wise onto the same nodes;
  4. E_t = (1/phi) div(phi D grad E) + f/tau_E, stimulus at the apex.

    # synthetic biventricular geometry (written to a NIfTI file first)
    python examples/karma_3d_nifti.py --t-end 60

    # your segmentation: labels for myocardium, LV and RV cavities,
    # and the apex->base direction in voxel-array axes (or --base-label)
    python examples/karma_3d_nifti.py --nifti heart.nii.gz --myo 3 --lv 1 --rv 2 \\
        --long-axis 0 0 1 --scale 2.5 --h 3.5

Units: positions are file units (usually mm) times ``--scale``.  The Karma
parameters are dimensionless; the default scale 2.5 makes a ~100 mm heart
about the size of the paper's 250-unit cylinder.  Replace D_f, D_s, D_n with
your values (defaults D_f = 1.171, D_s = D_n = D_f / 4).
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import cmdjax as cj
from cmdjax import fibres as fb
from cmdjax import nifti as nf
from cmdjax.tensor_cmd import TensorCMD


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nifti", default=None, help="label file; default: synthetic ventricles")
    p.add_argument("--myo", type=int, nargs="+", default=[3])
    p.add_argument("--lv", type=int, nargs="+", default=[1])
    p.add_argument("--rv", type=int, nargs="+", default=[2], help="use --rv -1 for no RV")
    p.add_argument("--long-axis", type=float, nargs=3, default=None,
                   help="apex->base direction in array axes (default 0 0 1 if no --base-label)")
    p.add_argument("--base-label", type=int, nargs="+", default=None)
    p.add_argument("--scale", type=float, default=2.5, help="file units -> model units")
    p.add_argument("--h", type=float, default=2.5,
                   help="mean grid spacing in model units (Karma fronts need about 3 or less)")
    p.add_argument("--nc", type=int, default=4)
    p.add_argument("--width", type=float, default=None, help="phase-field width (default 2 h)")
    p.add_argument("--alpha", type=float, nargs=2, default=[60.0, -60.0], help="helix endo, epi (deg)")
    p.add_argument("--beta", type=float, nargs=2, default=[0.0, 0.0], help="sheet endo, epi (deg)")
    p.add_argument("--d-fibre", type=float, default=1.171)
    p.add_argument("--d-sheet", type=float, default=None)
    p.add_argument("--d-normal", type=float, default=None)
    p.add_argument("--dt", type=float, default=None, help="default: 0.9 x estimated limit")
    p.add_argument("--t-end", type=float, default=150.0)
    p.add_argument("--snapshots", type=float, nargs="+", default=None)
    p.add_argument("--out", default="karma_3d_nifti.png")
    args = p.parse_args()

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
    F = fb.ldrb_from_labels(seg.labels, myo=args.myo, lv=args.lv, rv=rv, base=args.base_label,
                            long_axis=long_axis, spacing=seg.spacing,
                            alpha_endo=args.alpha[0], alpha_epi=args.alpha[1],
                            beta_endo=args.beta[0], beta_epi=args.beta[1])
    print(f"LDRB fibres: {time.perf_counter() - t0:.1f}s")

    tissue = F.region
    h = args.h
    width = args.width or 2.0 * h
    grids = nf.grids_for_mask(tissue, seg.spacing, nc=args.nc, h=h, width=width)
    phi = nf.phase_field_on_grid(tissue, seg.spacing, grids, width)
    d_s = args.d_sheet if args.d_sheet is not None else args.d_fibre / 4
    d_n = args.d_normal if args.d_normal is not None else args.d_fibre / 4
    D = fb.tensor_on_grid(fb.fibre_tensor(F.f, F.s, F.n, args.d_fibre, d_s, d_n),
                          tissue, seg.spacing, grids)

    model = cj.Karma(tau_e=5.0, tau_n=250.0, gamma=args.d_fibre, e_h=3.0, e_n=1.0,
                     e_star=1.5414, re=0.8, m=3.0, sigmoid_k=None)
    sim = TensorCMD(grids, model, 1.0, D, phi=phi)
    dt_max = sim.max_stable_dt()
    dt = args.dt or min(dt_max, 0.05)
    sim = TensorCMD(grids, model, dt, D, phi=phi)
    print(f"device={jax.devices()[0]}  grid={'x'.join(str(g.np_) for g in grids)}  "
          f"dt={dt:.4g} (estimated limit {dt_max:.4g})  w={width:.3g}")

    # stimulus: tissue within 15 units of the apex
    X, Y, Z = sim.coords()
    mask = np.asarray(sim.mask) > 0
    apex = np.argwhere(fb.surfaces_from_labels(seg.labels, args.myo, args.lv, rv, args.base_label,
                                               long_axis, seg.spacing)["apex"]).mean(0)
    apex = apex * np.asarray(seg.spacing)
    near = (X - apex[0]) ** 2 + (Y - apex[1]) ** 2 + (Z - apex[2]) ** 2 < 15.0**2
    state = (jnp.asarray(np.where(near & mask, 3.0, 0.0)), jnp.asarray(np.where(mask, 0.5, 0.0)))

    snaps = sorted(args.snapshots or [args.t_end / 3, 2 * args.t_end / 3, args.t_end])
    frames, t_now = [], 0.0
    t0 = time.perf_counter()
    for t in snaps:
        state, _ = sim.run(state, t - t_now)
        t_now = t
        frames.append((t, np.asarray(state[0])))
        print(f"  t = {t:g}", flush=True)
    wall = time.perf_counter() - t0
    steps = int(round(t_now / dt))
    print(f"{steps} steps in {wall:.1f}s ({1e3 * wall / steps:.3f} ms/step, incl. compile)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xi, yi, zi = (g.x_interior for g in grids)
    jm = len(yi) // 2
    km = int(np.argmin(np.abs(zi - (zi[0] + 0.6 * (zi[-1] - zi[0])))))
    fig, axs = plt.subplots(2, len(frames) + 1, figsize=(3.6 * (len(frames) + 1), 7), squeeze=False)
    for c, (t, e) in enumerate(frames):
        for r, (sl, xa, ya, lab) in enumerate([((slice(None), jm, slice(None)), xi, zi, "x-z"),
                                                ((slice(None), slice(None), km), xi, yi, "x-y")]):
            ax = axs[r, c]
            ax.pcolormesh(xa, ya, np.where(phi[sl] > 0.5, e[sl], np.nan).T, vmin=0, vmax=3,
                          shading="auto")
            ax.contour(xa, ya, phi[sl].T, levels=[0.5], colors="0.4", linewidths=0.8)
            ax.set_title(f"E, {lab} slice, t={t:g}", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    # fibre directions on the x-y slice (projected), from the voxel field
    ax = axs[1, -1]
    vz = int(round(zi[km] / seg.spacing[2]))
    ff, reg = F.f[:, :, vz], tissue[:, :, vz]
    vx, vy = np.arange(reg.shape[0]) * seg.spacing[0], np.arange(reg.shape[1]) * seg.spacing[1]
    st = max(1, reg.shape[0] // 30)
    VX, VY = np.meshgrid(vx[::st], vy[::st], indexing="ij")
    rr = reg[::st, ::st]
    ax.quiver(VX[rr], VY[rr], ff[::st, ::st, 0][rr], ff[::st, ::st, 1][rr], pivot="mid",
              headwidth=0, headlength=0, headaxislength=0, scale=40)
    ax.set_title("fibres (x-y projection)", fontsize=9)
    ax.set_aspect("equal")
    ax = axs[0, -1]
    ax.pcolormesh(xi, zi, phi[:, jm, :].T, shading="auto", cmap="gray")
    ax.set_title("phase field, x-z", fontsize=9)
    ax.set_aspect("equal")
    fig.suptitle("Karma on a NIfTI anatomy: LDRB fibres + phase field (TensorCMD)")
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()
