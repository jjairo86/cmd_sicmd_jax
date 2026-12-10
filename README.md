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
pip install -e .[examples,test]        # CPU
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
* `examples/benchmark_solvers.py`: per-step timing of every back-end.

## Layout

```
cmdjax/chebyshev.py     Lobatto points, D1, D2
cmdjax/multidomain.py   overlapping grid, windowed D2hat, no-flux elimination, interpolation
cmdjax/solvers.py       linear-solver back-ends
cmdjax/models.py        Karma, minimal ventricular (Bueno-Orovio 2008)
cmdjax/integrators.py   CMD, SICMD (1-D), SICMD-ADI (PR / LOD)
```

## Assumptions to check against the Fortran code

* The ADI variant: the thesis cites LeVeque (2007) without specifying one.
  Both PR and LOD are provided.
* The minimal ventricular parameters are the EPI set of Bueno-Orovio et al.
  (2008), with `u_so = 0.55` and `u_s = 1.15`.
* Look-up tables are not used, because evaluating `tanh`/`exp` directly is
  cheaper on GPU.
