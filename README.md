# cmdjax: Chebyshev multidomain CMD / SICMD solvers in JAX

A JAX port of the Chebyshev multidomain pseudospectral methods for
reaction-diffusion (cardiac) models from

* J. Rodríguez-Padilla, *PhD thesis*, Ch. 4 (CMD, SICMD, ICMD).
* J. Rodríguez-Padilla & D. Olmos-Liceaga, *Math. Comput. Simul.* (2018),
  doi:10.1016/j.matcom.2018.03.013.
* J. Rodríguez-Padilla & D. Olmos-Liceaga, *IJMSSC* 9(4) (2018) 1850025.

The code is device-agnostic: the same scripts run on CPU, GPU or TPU, depending
on the JAX install (`pip install -e .[cuda]` for NVIDIA GPUs).

## Install and test

```bash
pip install -e .[examples,test,nifti]  # CPU
pip install -e .[examples,test,cuda]   # NVIDIA GPU (CUDA 12)
pytest
```

## Usage

```python
import jax.numpy as jnp
import cmdjax as cj

gx = cj.Grid1D(0.0, 120.0, ni=35, nc=4)   # 35 subdomains x 4 Lobatto points -> 72 pts
gy = cj.Grid1D(0.0, 120.0, ni=35, nc=4)
sim = cj.Simulation([gx, gy], cj.Karma(re=0.9), dt=0.1,
                    method="sicmd", adi="pr", solver="dense")
X, Y = sim.coords()                       # interior nodes (the unknowns)
state = (jnp.asarray(e0(X)), jnp.full(sim.shape, 0.5))
state, snaps = sim.run(state, t_end=1000.0, save_every=50.0)
E_full = sim.full(state[0])               # add the no-flux end values back
```

## Method

**Grid** (`multidomain.Grid1D`): `ni` equal subintervals with `nc`
Chebyshev–Lobatto points each. Neighbours overlap in two points, so
`Np = (nc-2)*ni + 2`. Each subdomain evaluates `4/ell^2 * D2` at its `nc-2`
interior points, and these interiors partition the global interior. The two end
values come from the no-flux rows of `D1` (eq. 4.6), which are eliminated to
give the reduced operator `D2hat` of size `(Np-2)^2`. It is banded with
half-bandwidth `nc-2`.

**CMD** (explicit Euler, eq. 4.5). The Laplacian is applied matrix-free: the
field is gathered into its `(ni, nc)` overlapping windows and multiplied by one
small dense `D2` (a batched GEMM). This is the block-sparse product in the form
GPUs like best. No sparse format is involved.

**SICMD** (eq. 4.7): `(I - dt D D2hat) V^{n+1} = V^n + dt R(V^n)`, with gating
variables advanced by explicit Euler. In 2-D/3-D the diffusion is split by ADI:

* `adi="pr"`: Peaceman–Rachford (2-D only). Each half step is implicit in one
  direction and explicit in the other, with the reaction split evenly. It is
  second order for the diffusion.
* `adi="douglas"`: Douglas–Gunn, available in any dimension. It is second
  order and unconditionally stable for the diffusion in 3-D, where
  Peaceman–Rachford is not. This is the default in 3-D.
* `adi="lod"`: locally one-dimensional (Yanenko) splitting, available in any
  dimension. It is first order and the literal extension of (4.7).

With a fixed `dt`, the matrix `I - c D2hat` never changes, so it is factored
**once**. Each step only performs batched solves along every grid line.

### Linear-solver back-ends (`solver=`)

| backend    | what it does | when to use |
|------------|--------------|-------------|
| `dense`    | precomputed inverse, one GEMM per sweep | default; fastest on GPU up to Np ≈ 1–2k per direction |
| `lu`       | dense LU factors, `jax.scipy.linalg.lu_solve` (TRSM) | if you distrust the explicit inverse |
| `banded`   | banded LU without pivoting (like the Fortran CSR L/U), `lax.scan` forward/back substitution vectorised over lines | very large Np: O(Np·nc) memory and work |
| `spsolve`  | `jax.experimental.sparse.linalg.spsolve` (cuSOLVER sparse QR on GPU, SciPy on CPU) | comparison only: it refactorizes every call and has no `vmap`, so the batch is solved as one block-diagonal system |
| `bicgstab` | matrix-free Krylov with the windowed operator (A is non-symmetric, so no CG) | variable coefficients or anisotropy, where a fixed factorization isn't possible |

`examples/benchmark_solvers.py` times them on your device. Reference timings on
a 4-core CPU in float64, ms per 2-D SICMD step (PR, nc = 8):

| Np × Np | CMD | dense | lu | banded | spsolve | bicgstab |
|---|---|---|---|---|---|---|
| 152² | 0.39 | 0.82 | 1.40 | 1.17 | 34.9 | 1.37 |
| 302² | 2.23 | 3.62 | 6.82 | 3.72 | 135 | 4.40 |
| 602² | 4.87 | 11.4 | 29.6 | 14.6 | – | 20.4 |

CMD is cheaper per step but needs a dt 10–1000× smaller to stay stable. The
Karma spiral runs stably with SICMD at dt = 3.5 on 150², as reported in the
thesis.

### 3-D

Pass three grids: `cj.Simulation([gx, gy, gz], model, dt, method=...)`. CMD is
eq. (16) of the 2018 IJMSSC paper. SICMD uses Douglas–Gunn by default. Each
sweep solves all `Np²` lines of one direction in a single batched call. CPU
float64 timings in ms per step (Karma, nc = 4, Douglas):

| Np³ | CMD | dense | lu | banded | bicgstab |
|---|---|---|---|---|---|
| 32³ | 1.0 | 1.2 | 1.5 | 1.3 | 1.9 |
| 72³ | 6.9 | 10.5 | 31.4 | 17.6 | 13.8 |
| 152³ | 117 | 184 | 321 | 249 | 210 |

### Rotational anisotropy and irregular geometry (`cmdjax.anisotropic`)

`AnisotropicCMD` implements Sec. 3.3–3.4 of the IJMSSC paper. The diffusion
tensor (eq. 17) has fibres rotating linearly with z by `delta_theta_deg`. The
tissue is embedded in the box with a phase field φ
(`cylinder_phase_field`), and the solved equation is
`E_t = (1/φ) ∇·(φ D ∇E) + f/τ_E` (eq. 22), which imposes no-flux on the tissue
surface without writing eq. (20) per subdomain. All derivatives, including
`E_xy = Dx(Dy E)`, are windowed multidomain products. The expansion is eq. (23)
plus the term `φ_z D_t E_z`, which is zero for the paper's cylinder but needed
for general shapes. Time stepping is explicit (CMD) because the mixed terms
rule out ADI. Points with φ < 0.005 are frozen.

```python
from cmdjax.anisotropic import AnisotropicCMD, cylinder_phase_field
sim = AnisotropicCMD([gx, gy, gz], model, 0.01, d_par=1.171, d_perp=0.29, d_trans=0.29,
                     delta_theta_deg=120, phi=phi)   # phi on the interior grid
```

The paper does not list D∥, D⊥1 and D⊥2. The example uses D⊥ = D∥/4, which you
should replace with your values.

### Anatomy from NIfTI segmentations, rule-based fibres (`nifti`, `fibres`, `TensorCMD`)

MRI/CT label volumes can be used as the phase field, with LDRB fibres
(Bayer et al. 2012) giving a full, spatially varying diffusion tensor.

```python
from cmdjax import nifti, fibres
from cmdjax.tensor_cmd import TensorCMD

seg = nifti.load_segmentation("heart.nii.gz", scale=2.5)    # file units -> model units
# labels: 1 LV pool, 2 RV pool, 3 LV myo, 4 RV myo, 5 base (example numbering)
F = fibres.ldrb_from_labels(seg.labels, myo=[3, 4], lv=1, rv=2, base=5,
                            spacing=seg.spacing, alpha_endo=60, alpha_epi=-60,
                            beta_endo=0, beta_epi=0)
grids = nifti.grids_for_mask(F.region, seg.spacing, nc=4, h=2.5, width=5.0)
phi = nifti.phase_field_on_grid(F.region, seg.spacing, grids, width=5.0)
D = fibres.tensor_on_grid(fibres.fibre_tensor(F.f, F.s, F.n, 1.171, 0.29, 0.29),
                          F.region, seg.spacing, grids)
sim = TensorCMD(grids, model, dt, D, phi=phi)   # check dt against sim.max_stable_dt()
```

* **Phase field**: signed distance to the mask surface
  (`distance_transform_edt`, voxel size respected, lightly smoothed),
  interpolated onto the Chebyshev nodes, then `phi = (1 - tanh(d/w))/2`.
  The box is the bounding box plus about 3 w. Work is in the voxel frame
  (x = index × spacing); `Segmentation.to_world` maps back with the affine.
  Keep w well below the thinnest wall (e.g. the RV free wall).
* **Fibres** (`fibres.ldrb`): four Laplace solves on the myocardium voxels
  (transmural from LV endo, RV endo, epi; apex to base), Bayer's frames and
  bislerp. Base from a label (`base=`) or an apex→base vector
  (`long_axis=`). `rv=None` gives the single-wall rule (one ventricle, slab,
  cylinder shell). The transmural blend interpolates the angles linearly by
  default (`transmural="linear"`). The paper's `transmural="bayer"` bislerps
  rotated frames, which jumps when α_endo − α_epi > 90°. The default angles
  are Bayer's (α 40/−50, β −65/25). Large volumes use CG for the Laplace
  solves (faster if `pyamg` is installed). Ventricles only; atria need
  different rules.
* **Tensor**: `D = D_f ffᵀ + D_s ssᵀ + D_n nnᵀ`, extended outside the tissue by
  nearest value, smoothed, and interpolated component-wise (no fibre sign
  ambiguity).
* **`TensorCMD`**: explicit CMD for `(1/φ) ∇·(φ D(x) ∇E)` with all mixed terms,
  in flux form (6 windowed D1 products per step, no derivatives of D). The
  box faces get `n·D∇E = 0`. It reduces to `AnisotropicCMD` away from the
  faces. Karma fronts need a grid spacing of about 3 model units or less.

`examples/karma_3d_nifti.py` runs the whole pipeline on a NIfTI file (or on
a synthetic biventricular geometry written to NIfTI when no file is given).

### Full bidomain model (`cmdjax.bidomain`)

`Bidomain` solves the parabolic-elliptic bidomain equations with full,
spatially varying intra- and extracellular tensors (scaled as diffusivities,
σ/(χ C_m)) on a 2-D or 3-D box, with an optional phase field for the tissue:

```
dV/dt = (1/φ) ∇·(φ σ_i ∇(V + u_e)) + R_V,
0     = ∇·(φ σ_i ∇V) + ∇·(S ∇u_e),     S = φ(σ_i + σ_e) + (1 − φ) σ_b.
```

`sigma_bath=None` approximates an insulated tissue (σ_b = 1e-3 × tissue
value); a number immerses the tissue in a conducting bath. The gauge of u_e is
fixed by a rank-one augmentation (φ-weighted mean of u_e over the tissue is 0).
Operators are matrix-free in flux form (as `TensorCMD`). Linear systems are
solved by GMRES preconditioned with the fast diagonalisation of the
constant-coefficient operator (small dense GEMMs, GPU friendly).

* `scheme="decoupled"` (default): elliptic solve from Vⁿ, then
  `parabolic="implicit"` (SICMD-like, unconditionally stable for the
  diffusion) or `"explicit"` (CMD-like, same limit as monodomain with σ_i).
* `scheme="coupled"`: backward Euler on the 2×2 block system, with a block
  preconditioner that inverts the constant-coefficient 2×2 system mode by mode.

```python
from cmdjax import Bidomain, fibres
si = fibres.fibre_tensor(F.f, F.s, F.n, 1.74, 0.193, 0.193)  # Clerc, mS/cm: rescale by 1/(χ C_m)
se = fibres.fibre_tensor(F.f, F.s, F.n, 6.25, 2.36, 2.36)
sim = Bidomain(grids, model, dt, si_grid, se_grid, phi=phi)   # sigma_bath=... for a bath
state = sim.initial_state(V0, n0)          # (V, *gates, u_e); u_e is solved from V0
state, snaps = sim.run(state, t_end, save_every=10.0)
```

The derivation (diffuse-domain form, gauge, schemes, stability proofs,
preconditioner, GPU notes, measured costs) is in
`docs/bidomain/bidomain.pdf`. With equal anisotropy ratios (σ_e = λσ_i) the
solver reproduces `TensorCMD` with D = λ/(1+λ) σ_i to 1e-8 (tested).
Insulated phase-field tissue is the expensive case (≈200 GMRES iterations
per cold solve). In a running simulation it is much cheaper with the defaults
(plain fast diagonalisation, `tol=1e-6`, `restart=30`) and the opt-in
switches below. On the 2-D insulated disc they take a step from 281 ms to
31 ms (3-D sphere, 32³: 649 → 50 ms), with V within 1e-5 of a tight solve:

```python
sim = Bidomain(grids, model, dt, si, se, phi=phi,
               extrapolate=True,   # GMRES starts from 2 u_e^n - u_e^{n-1}
               solve_every=2)      # optional: u_e every 2 steps, extrapolated in between
state = sim.initial_state(V0, n0)  # now (V, *gates, aux, u_e); sim.gates(state) gives the gates
```

`solve_every=k` adds about 1e-3 (k = 2) to 6e-3 (k = 4) relative error in V,
well below the O(dt) splitting error. Details and measurements are in
`docs/bidomain/bidomain.pdf`, section "Cheaper elliptic solves".

### Precision

`import cmdjax` enables float64, which spectral accuracy needs. Set
`CMDJAX_X64=0` to use float32. That is much faster on consumer GPUs, which
have weak fp64 throughput.

## Examples

* `examples/karma_1d.py`: the 1-D convergence study of Tables 4.3–4.10 (error
  eq. 4.10 against a fine CMD reference). `--model mv` runs the minimal
  ventricular model.
* `examples/karma_2d_spiral.py`: spiral-wave initiation by the broken-front
  protocol of the 2018 paper, Sec. 7.1.
* `examples/karma_2d_animation.py`: animation (MP4 via ffmpeg, or GIF) of the
  spiral simulation; `--show-n` adds a panel for the gate variable n.
* `examples/karma_3d_scroll.py`: 3-D scroll wave (broken front, optional
  `--twist`) with SICMD + Douglas ADI or CMD. Saves z slices and an x-z slice.
* `examples/karma_3d_anisotropic.py`: the cylindrical slab with 120° fibre
  rotation from the IJMSSC paper (CMD, phase field). Saves E = 1.2 level curves
  on the bottom, middle and top planes.
* `examples/karma_3d_nifti.py`: NIfTI segmentation → phase field + LDRB
  fibres → Karma with `TensorCMD` (needs `pip install -e .[nifti]`).
* `examples/karma_3d_nifti_video.py`: MP4/GIF of the wave on the anatomy
  (myocardium surface coloured by E, PyVista offscreen, orbiting camera,
  optional cut-away). Simulates once into an `.npz`; `--render-only`
  re-renders. Needs `pip install -e .[nifti,video]`.
  `--xdmf heart.xdmf` also writes a tissue-only XDMF + HDF5 for ParaView
  (`cmdjax.export.write_xdmf`): hexahedral cells with mean φ ≥ 0.5, E as a
  time series, plus φ, the fibre direction and D. `--xdmf-world` writes
  scanner coordinates (NIfTI affine) to overlay the images; `--no-video`
  skips the rendering.
* `examples/karma_3d_nifti_scroll_video.py`: scroll waves on the NIfTI
  anatomy (monodomain, LDRB fibres, `TensorCMD`) and a video of V on the
  myocardium surface. A planar S1 front starts at the apex; when it reaches
  `--break-at` of the apex-base length, one side of a plane through the long
  axis is reset to rest (`--protocol reset`, as in `karma_3d_scroll.py`), or a
  cross-field S2 is applied when the S1 waveback gets there
  (`--protocol cross`). The free ends curl into a counter-rotating scroll-wave
  pair. `--cut-normal` / `--cut-flip` set the plane. Same `--render-only`,
  `--xdmf`, `--clip`, `--pick-view`, `--camera cam.json` and `--orbit`
  options as the other video scripts; the synthetic ventricles are used when
  no `--nifti` is given. Resolution: `--ni` (subintervals, one value or
  x y z) and `--nc` (points per subinterval), or a target spacing `--h`.
  The defaults (`--h 1.8 --nc 6`) are finer than the other NIfTI scripts
  because the cross-fibre front is only ~1.2 units wide; `--h 2.5 --nc 4`
  gives visible undershoots and ripples behind the fronts, and the script
  warns when the grid is that coarse.
* `examples/karma_3d_bidomain_nifti_scroll_video.py`: the bidomain version
  of the scroll-wave script (σ_i, σ_e from the LDRB frame, bath by default),
  with V (jet, left) and φ_e (diverging, right) side by side and the same
  `--pick-view` / `--camera` / `--orbit`, `--render-only`, `--xdmf`, `--ni` /
  `--nc` options. The default protocol is `--protocol cross` (cross-field
  S2), which gave a sustained scroll wave on the synthetic heart at
  `--scale 1.5`; `--protocol reset` needs a larger heart (`--scale 2.5` or
  more). About 0.9 s/step on 4 CPU cores at `--scale 1.5 --h 2.5 --nc 4`;
  use a GPU for the default resolution.
* `examples/benchmark_solvers.py`: per-step timing of every back-end, with
  `--dim 3` for 3-D.
* `examples/karma_2d_bidomain.py`: broken-front spiral with the full bidomain
  model (Clerc conductivities, unequal anisotropy). `--scheme coupled`,
  `--parabolic explicit`, `--disc [--bath S]` for a phase-field disc, and
  `--compare-mono` for the equivalent monodomain side by side.
* `examples/karma_2d_bidomain_animation.py`: MP4/GIF of spiral-wave
  generation with the bidomain model, V on the left and φ_e on the right
  (sample: `docs/bidomain/karma_bidomain_spiral.mp4`).
* `examples/karma_3d_bidomain_nifti_video.py`: the NIfTI pipeline of
  `karma_3d_nifti_video.py` (LDRB fibres → σ_i and σ_e, phase field) with the
  bidomain model; video of V (jet, left) and φ_e (diverging, right) on the
  myocardium surface. The heart sits in a conducting bath by default
  (`--bath`, mS/cm); `--insulated` is much slower. Sample (smaller heart,
  `--scale 1.5 --dt 0.5 --t-end 250`): `docs/bidomain/bidomain_heart.mp4`.
  `--pick-view` opens an interactive PyVista window before rendering: orient
  the heart, press `q` (or close it), and that camera is used for both panels;
  `--camera cam.json` saves it (or, without `--pick-view`, loads it) so
  `--render-only` runs can reuse the view. Add `--orbit 0` for a fixed camera.
* `examples/benchmark_bidomain.py`: ms/step and GMRES iterations of the
  bidomain schemes for a box, a disc in a bath and an insulated disc.

## Layout

```
cmdjax/chebyshev.py     Lobatto points, D1, D2
cmdjax/multidomain.py   overlapping grid, windowed D2hat, no-flux elimination, interpolation
cmdjax/solvers.py       linear-solver back-ends
cmdjax/models.py        Karma, minimal ventricular (Bueno-Orovio 2008)
cmdjax/integrators.py   CMD, SICMD (1-D), SICMD-ADI (PR / Douglas / LOD), 1-D to 3-D
cmdjax/anisotropic.py   3-D CMD with rotational anisotropy and a phase field
cmdjax/tensor_cmd.py    3-D CMD with a full spatially varying tensor D(x) and a phase field
cmdjax/bidomain.py      full bidomain model (2-D/3-D), phase field or bath, FDM-preconditioned GMRES
cmdjax/nifti.py         NIfTI masks -> signed distance -> phase field on the Chebyshev grid
cmdjax/fibres.py        rule-based (LDRB) fibres and diffusion tensors
cmdjax/export.py        tissue-only XDMF + HDF5 time series for ParaView
```

## Assumptions to check against the Fortran code

* The ADI variant: the thesis cites LeVeque (2007) without specifying one.
  PR, Douglas–Gunn and LOD are provided.
* The anisotropic diffusivities, and the phase-field profile (a tanh of the
  distance to the cylinder wall, about 2 grid spacings wide).
* The minimal ventricular parameters are the EPI set of Bueno-Orovio et al.
  (2008), with `u_so = 0.55` and `u_s = 1.15`.
* Look-up tables are not used, because evaluating `tanh`/`exp` directly is
  cheaper on GPU.
