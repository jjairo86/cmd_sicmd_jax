"""Bidomain equations on the Chebyshev multidomain grid, with a phase field.

Parabolic-elliptic form (Tung 1978; Sundnes et al. 2006), scaled by the
membrane capacitance and surface-to-volume ratio so that the conductivities
are diffusivities (sigma / (chi C_m)), as ``model.diffusion`` is for the
monodomain codes:

    dV/dt = (1/phi) div(phi s_i grad(V + u_e)) + R_V(V, w),
    dw/dt = R_w(V, w),
    0     = div(phi s_i grad V) + div(S grad u_e),
    S     = phi (s_i + s_e) + (1 - phi) s_b,

with ``s_i``, ``s_e`` symmetric tensor fields (e.g. from rule-based fibres,
:func:`cmdjax.fibres.fibre_tensor` once with intracellular and once with
extracellular values) and ``phi`` the phase field of the tissue
(:mod:`cmdjax.nifti`).  ``s_b`` is the conductivity of the region outside
the tissue: a real bath (diffuse-domain formulation of a tissue immersed in
a conducting bath), or, by default, a tiny multiple of the tissue value,
which approximates an insulated tissue and keeps the elliptic operator
invertible on the whole box.  The box faces carry n . K grad = 0 for both
potentials (see the derivation note, ``docs/bidomain/bidomain.pdf``).

The elliptic operator has the constants as null space (pure Neumann).  The
gauge is fixed by the rank-one augmentation

    A u + c <w, u> 1 = b,      <w, 1> = 1,

which is non-singular, returns the solution with <w, u_e> = 0 when b is
compatible, and removes the incompatible part of b (a discretisation
residue) along the constants otherwise.  The default weight is the
phi-weighted nodal mean over the tissue.

Every operator is applied matrix-free in flux form with windowed
multidomain D1 products (as :class:`~cmdjax.tensor_cmd.TensorCMD`).  The
linear systems are solved with GMRES (the collocation operators are not
symmetric) preconditioned by the fast diagonalisation of the
constant-coefficient operator (Lynch, Rice & Thomas 1964): every 1-D
flux-form operator is diagonalised once, and the preconditioner is three
(or two) small dense GEMMs per direction plus a pointwise division, which
is the operation GPUs do best.  For strongly varying coefficients the
diagonalisation is wrapped in a pointwise scaling by the local conductivity.

Time stepping (``scheme=``):

``"decoupled"`` (default) per step: elliptic solve for u_e^n from V^n, then
    ``parabolic="implicit"``: (I - dt L_i) V^{n+1} = V^n + dt L_i u_e^n + dt R_V^n
    ``parabolic="explicit"``: V^{n+1} = V^n + dt (L_i (V^n + u_e^n) + R_V^n)
    with L_i = (1/phi) div(phi s_i grad .).  Gates by explicit Euler.
``"coupled"`` backward Euler on the 2x2 block system for (V^{n+1}, u_e^{n+1})
    with explicit reaction; block-preconditioned GMRES whose preconditioner
    inverts the constant-coefficient 2x2 system mode by mode.

The state is ``(V, *gates, u_e)``: u_e is carried to warm-start the solver.
Use :meth:`Bidomain.initial_state` to build it.

Cheaper elliptic solves (decoupled scheme, both opt-in):

``extrapolate=True`` starts GMRES from the linear extrapolation
    2 u_e^n - u_e^{n-1} instead of u_e^n (about 35-40% fewer iterations,
    no accuracy cost).
``solve_every=k`` solves for u_e only every k steps and extrapolates
    linearly in time from the last two solutions in between.  The error
    grows like k^2 (about 1e-3 relative in V for k = 2 and 6e-3 for k = 4
    with Karma at dt = 0.25), well below the O(dt) splitting error.

With either option the state carries one extra entry before u_e,
``(V, *gates, aux, u_e)`` with ``aux = (u_e at the previous solve, u_e at
the last solve, step counter)``, so ``state[-1]`` is still u_e and the gates
are ``state[1:-2]`` (use :meth:`Bidomain.gates`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .integrators import Simulation
from .tensor_cmd import _d1_zero_ends

#: tensor component order: 2-D (xx, yy, xy); 3-D as :mod:`cmdjax.tensor_cmd`.
_PAIRS = {2: ((0, 0), (1, 1), (0, 1)),
          3: ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))}


def tensor_components(d, ndim, shape):
    """Return a tensor field as a (ncomp, *shape) array, ncomp = 3 (2-D) or 6
    (3-D).  ``d`` may be a scalar (isotropic), (ndim, ndim, ...) or
    (ncomp, ...), constant or already on the grid."""
    pairs = _PAIRS[ndim]
    d = np.asarray(d, dtype=float)
    if d.ndim == 0:
        out = np.zeros((len(pairs),) + tuple(shape))
        out[:ndim] = d
        return out
    if d.shape[:2] == (ndim, ndim):
        d = np.stack([d[i, j] for i, j in pairs])
    if d.shape[0] != len(pairs):
        raise ValueError(f"tensor must have shape ({len(pairs)}, ...) or ({ndim}, {ndim}, ...)")
    if d.ndim == 1:  # constant tensor
        d = d.reshape(d.shape + (1,) * len(shape))
    return np.broadcast_to(d, (len(pairs),) + tuple(shape)).copy()


def _comp_index(ndim):
    idx = {}
    for c, (i, j) in enumerate(_PAIRS[ndim]):
        idx[i, j] = idx[j, i] = c
    return idx


# ------------------------------------------------------------ 1-D matrices
def _d1hat_matrix(g):
    """Dense (n x n) first derivative at interior points of interior data,
    no-flux end values eliminated (what ``Grid1D.ops_d1`` applies)."""
    n, npt = g.n, g.np_
    full = np.zeros((n, npt))
    for mu in range(g.ni):
        for i in range(1, g.nc - 1):
            full[mu * (g.nc - 2) + i - 1, g.windows[mu]] = g.d1[i]
    inner = full[:, 1:-1]
    ends = full[:, [0, npt - 1]]
    return inner + ends @ g.bc, full[:, 1:-1]


def flux_laplacian_1d(g):
    """The 1-D constant-coefficient flux-form operator D1z @ D1hat (n x n),
    i.e. what :class:`Bidomain` applies along one axis with K = 1."""
    d1hat, d1z = _d1hat_matrix(g)
    return d1z @ d1hat


class FastDiagonalization:
    """Inverse of sum_i k_i G_i or of alpha I - beta sum_i k_i G_i by
    eigen-decomposition of each 1-D operator G_i.

    ``basis="flux"`` (default) takes G_i = D1z D1hat, the 1-D version of the
    flux-form operator that :class:`Bidomain` applies, so that the
    preconditioner is the exact inverse of the discrete constant-coefficient
    diagonal-tensor operator.  For nc >= 7 or so it has a few complex
    conjugate eigenvalue pairs, so the transforms are done in complex
    arithmetic (the result is real up to round-off and its real part is
    returned).  ``basis="d2"`` takes G_i = D2hat (one D2 per window,
    eq. 4.7): real spectrum and cond(V) < 3, but only spectrally equivalent
    to the flux operator, which costs Krylov iterations at small nc.

    In both cases the eigenvalues are non-positive (real parts) with a
    single zero, the constant mode, which is put first."""

    def __init__(self, grids, dtype, basis="flux"):
        self.lam, self.v_t, self.vinv_t = [], [], []
        cplx = False
        mats = []
        for g in grids:
            a = flux_laplacian_1d(g) if basis == "flux" else g.d2hat().toarray()
            w, v = np.linalg.eig(a)
            if np.abs(w.imag).max() > 1e-10 * np.abs(w.real).max():
                cplx = True
            else:
                w, v = w.real, v.real
            order = np.argsort(-w.real)  # zero (constant) mode first
            w, v = w[order], v[:, order]
            w[0] = 0.0
            mats.append((w, v))
        self.complex = cplx
        cdtype = jnp.result_type(dtype, jnp.complex64) if cplx else dtype
        for w, v in mats:
            self.lam.append(w.astype(complex) if cplx else w)
            self.v_t.append(jnp.asarray(v.T, cdtype))
            self.vinv_t.append(jnp.asarray(np.linalg.inv(v).T, cdtype))
        self.ndim = len(grids)
        self.dtype = dtype

    def symbol(self, k):
        """sum_i k_i lambda_i on the tensor grid of modes (NumPy)."""
        out = 0.0
        for ax, (lam, ki) in enumerate(zip(self.lam, k)):
            shp = [1] * self.ndim
            shp[ax] = lam.size
            out = out + ki * lam.reshape(shp)
        return out

    def to_modes(self, r):
        for ax in range(self.ndim):
            r = jnp.moveaxis(jnp.moveaxis(r, ax, -1) @ self.vinv_t[ax], -1, ax)
        return r

    def from_modes(self, r):
        for ax in range(self.ndim):
            r = jnp.moveaxis(jnp.moveaxis(r, ax, -1) @ self.v_t[ax], -1, ax)
        return r

    def make_inverse(self, inv_symbol):
        """Preconditioner r -> V diag(inv_symbol) V^{-1} r."""
        inv_symbol = jnp.asarray(inv_symbol)

        def apply(r):
            out = self.from_modes(inv_symbol * self.to_modes(r))
            return out.real.astype(self.dtype) if self.complex else out

        return apply


# ------------------------------------------------------------------ solver
class Bidomain(Simulation):
    """Bidomain model on a 2-D or 3-D Chebyshev multidomain box.

    Parameters
    ----------
    grids : two or three :class:`~cmdjax.multidomain.Grid1D`.
    model : reaction model (``model.diffusion`` is ignored).
    dt : time step.
    sigma_i, sigma_e : intra/extracellular conductivity tensors, scaled as
        diffusivities (sigma / (chi C_m)); scalar, (ndim, ndim[, ...]) or
        (ncomp[, ...]) on the interior grid.
    phi : phase field on the interior grid, or None (tissue fills the box).
    sigma_bath : conductivity outside the tissue (scalar or tensor).  None:
        ``bath_eps`` times the mean diagonal of sigma_i + sigma_e
        (approximately insulated tissue).
    scheme : "decoupled" or "coupled" (see the module docstring).
    parabolic : "implicit" or "explicit" (decoupled scheme only).
    precond : "fdm" (fast diagonalisation, default), "scaled" (fast
        diagonalisation with pointwise conductivity scaling) or "none".
        None means "fdm": in a running simulation "fdm" needs 3-4x fewer
        matvecs than "scaled" also on insulated phase-field tissue.
    tol, restart, maxiter : GMRES parameters (relative residual tolerance of
        the preconditioned system).  tol = 1e-6 changes V by about 1e-5
        relative to a 1e-12 solve; JAX's GMRES orthogonalises against the
        whole restart basis every iteration, so a short restart is cheaper.
    extrapolate : start the elliptic GMRES from 2 u_e^n - u_e^{n-1}
        (decoupled scheme; adds an entry to the state, see module docstring).
    solve_every : solve the elliptic problem every k steps and extrapolate
        u_e linearly in between (decoupled scheme; adds the same entry).
    fdm_basis : "flux" or "d2", see :class:`FastDiagonalization`.
    gauge_weights : weights w for <w, u_e> = 0, or None for phi / sum(phi).
    phi_min : points with phi < phi_min carry no V dynamics (frozen).
    """

    def __init__(self, grids, model, dt, sigma_i, sigma_e, phi=None, sigma_bath=None,
                 bath_eps=1e-3, scheme="decoupled", parabolic="implicit", precond=None,
                 tol=1e-6, restart=30, maxiter=20, gauge_weights=None, phi_min=0.005,
                 fdm_basis="flux", extrapolate=False, solve_every=1, dtype=None):
        if len(grids) not in (2, 3):
            raise ValueError("Bidomain needs two or three grids")
        super().__init__(grids, model, dt, method="cmd", dtype=dtype)
        self.scheme = scheme.lower()
        self.parabolic = parabolic.lower()
        if self.scheme not in ("decoupled", "coupled"):
            raise ValueError("scheme must be 'decoupled' or 'coupled'")
        if self.parabolic not in ("implicit", "explicit"):
            raise ValueError("parabolic must be 'implicit' or 'explicit'")
        if precond is None:
            precond = "fdm"
        if precond not in ("scaled", "fdm", "none"):
            raise ValueError("precond must be 'scaled', 'fdm' or 'none'")
        self.precond = precond
        self.tol, self.restart, self.maxiter = float(tol), int(restart), int(maxiter)
        self.extrapolate, self.solve_every = bool(extrapolate), int(solve_every)
        if self.solve_every < 1:
            raise ValueError("solve_every must be >= 1")
        self.has_aux = self.extrapolate or self.solve_every > 1
        if self.has_aux and self.scheme != "decoupled":
            raise ValueError("extrapolate / solve_every need scheme='decoupled'")
        nd, shape, dt_ = len(self.grids), self.shape, self.dtype
        self.ndim = nd
        self._idx = _comp_index(nd)
        self._g = [g.ops_d1(dt_) for g in self.grids]
        self._dz = [_d1_zero_ends(g, dt_) for g in self.grids]

        phi = np.ones(shape) if phi is None else np.broadcast_to(np.asarray(phi, float), shape)
        si = tensor_components(sigma_i, nd, shape)
        se = tensor_components(sigma_e, nd, shape)
        if sigma_bath is None:
            sigma_bath = bath_eps * float(np.mean((si + se)[:nd]))
        sb = tensor_components(sigma_bath, nd, shape)
        self.phi_np = phi
        self.phi = jnp.asarray(phi, dt_)
        mask = (phi >= phi_min).astype(float)
        self.mask = jnp.asarray(mask, dt_)
        self.inv_phi = jnp.asarray(mask / np.maximum(phi, phi_min), dt_)
        self.k_i = jnp.asarray(phi * si, dt_)                       # phi s_i
        self.k_s = jnp.asarray(phi * (si + se) + (1.0 - phi) * sb, dt_)  # S
        self.sigma_i_np, self.sigma_e_np = si, se

        w = phi if gauge_weights is None else np.broadcast_to(gauge_weights, shape)
        w = w / w.sum()
        self.w = jnp.asarray(w, dt_)

        # ---- preconditioner data (constant-coefficient symbols)
        self.fdm = FastDiagonalization(self.grids, dt_, basis=fdm_basis)
        tissue = phi > 0.5 if (phi > 0.5).any() else np.ones(shape, bool)
        kbar_i = [float(np.mean(si[a][tissue])) for a in range(nd)]
        kbar_s = [float(np.mean((si + se)[a][tissue])) for a in range(nd)]
        # local scalar conductivity of S relative to its tissue mean
        ks_np = phi * (si + se) + (1.0 - phi) * sb
        s_loc = np.mean(ks_np[:nd], axis=0) / np.mean(kbar_s)
        self._sqrt_s = jnp.asarray(1.0 / np.sqrt(s_loc), dt_)
        mu_s = self.fdm.symbol(kbar_s)
        mu_i = self.fdm.symbol(kbar_i)
        # gauge constant: magnitude of the first non-zero mode
        lam1 = min(abs(l[1].real) for l in self.fdm.lam)
        self.c_gauge = float(np.mean(kbar_s) * lam1)
        mu_s_reg = mu_s.copy()
        mu_s_reg.flat[0] = self.c_gauge  # augmented operator on the constant
        self._inv_ell = self.fdm.make_inverse(1.0 / mu_s_reg)
        a_par = 1.0 - self.dt * mu_i
        self._inv_par = self.fdm.make_inverse(1.0 / a_par)
        # coupled: per mode [[1 - dt mu_i, -dt mu_i], [mu_i, mu_s]], with the
        # gauge on the constant mode
        det = a_par * mu_s_reg + self.dt * mu_i * mu_i
        cd = jnp.result_type(dt_, jnp.complex64) if self.fdm.complex else dt_
        self._cp = tuple(jnp.asarray(t, cd) for t in
                         (mu_s_reg / det, self.dt * mu_i / det, -mu_i / det, a_par / det))
        self.step = jax.jit(self._step)

    # ------------------------------------------------------------ operators
    def div_k_grad(self, u, k):
        """div(K grad u) in flux form, K as (ncomp, *shape)."""
        g = [d1(u, ax) for ax, d1 in enumerate(self._g)]
        out = 0.0
        for i in range(self.ndim):
            qi = sum(k[self._idx[i, j]] * g[j] for j in range(self.ndim))
            out = out + self._dz[i](qi, i)
        return out

    def l_i(self, u):
        """L_i u = (1/phi) div(phi s_i grad u) (zero at frozen points)."""
        return self.inv_phi * self.div_k_grad(u, self.k_i)

    def elliptic_op(self, u):
        """div(S grad u) + c <w, u> (the gauge-augmented elliptic operator)."""
        return self.div_k_grad(u, self.k_s) + self.c_gauge * jnp.vdot(self.w, u)

    # ------------------------------------------------------ preconditioners
    def _m_ell(self, r):
        if self.precond == "none":
            return r
        if self.precond == "fdm":
            return self._inv_ell(r)
        return self._sqrt_s * self._inv_ell(self._sqrt_s * r)

    def _m_par(self, r):
        return r if self.precond == "none" else self._inv_par(r)

    def _m_cpl(self, r):
        rv, re = r
        if self.precond == "none":
            return r
        a, b, c, d = self._cp
        mv, me = self.fdm.to_modes(rv), self.fdm.to_modes(re)
        ov, oe = self.fdm.from_modes(a * mv + b * me), self.fdm.from_modes(c * mv + d * me)
        if self.fdm.complex:
            ov, oe = ov.real.astype(self.dtype), oe.real.astype(self.dtype)
        return ov, oe

    def _gmres(self, op, b, x0, m):
        x, _ = jax.scipy.sparse.linalg.gmres(op, b, x0=x0, tol=self.tol, atol=0.0,
                                              restart=self.restart, maxiter=self.maxiter,
                                              M=m, solve_method="incremental")
        return x

    # ---------------------------------------------------------------- solves
    def solve_elliptic(self, v, x0=None):
        """u_e with div(S grad u_e) = -div(phi s_i grad V), <w, u_e> = 0."""
        b = -self.div_k_grad(v, self.k_i)
        x0 = jnp.zeros_like(v) if x0 is None else x0
        u = self._gmres(self.elliptic_op, b, x0, self._m_ell)
        return u - jnp.vdot(self.w, u)

    def _par_op(self, v):
        return v - self.dt * self.mask * self.l_i(v)

    def _cpl_op(self, x):
        v, u = x
        return (v - self.dt * self.mask * self.l_i(v + u),
                self.div_k_grad(v, self.k_i) + self.elliptic_op(u))

    def _elliptic_aux(self, v, aux):
        """u_e for this step and the new aux entry (extrapolate/solve_every)."""
        up, us, n = aux
        k = self.solve_every

        def solve(_):
            x0 = 2.0 * us - up if self.extrapolate else us
            u = self.solve_elliptic(v, x0)
            return u, (us, u, n + 1)

        def skip(_):
            j = (n % k).astype(v.dtype)
            return us + (j / k) * (us - up), (up, us, n + 1)

        if k == 1:
            return solve(None)
        return jax.lax.cond(n % k == 0, solve, skip, None)

    def _step(self, state):
        dt = self.dt
        nx = 2 if self.has_aux else 1
        v, gates, ue = state[0], state[1:-nx], state[-1]
        rates = self.model.reaction((v,) + tuple(gates))
        m = self.mask
        aux = ()
        if self.has_aux:
            ue_new, a = self._elliptic_aux(v, state[-2])
            aux = (a,)
        if self.scheme == "coupled":
            rhs = (v + dt * m * rates[0], jnp.zeros_like(v))
            v_new, ue_new = self._gmres(self._cpl_op, rhs, (v, ue), self._m_cpl)
            ue_new = ue_new - jnp.vdot(self.w, ue_new)
        else:
            if not self.has_aux:
                ue_new = self.solve_elliptic(v, ue)
            if self.parabolic == "explicit":
                v_new = v + dt * m * (self.l_i(v + ue_new) + rates[0])
            else:
                rhs = v + dt * m * (self.l_i(ue_new) + rates[0])
                v_new = self._gmres(self._par_op, rhs, v, self._m_par)
        gates_new = tuple(s + dt * m * r for s, r in zip(gates, rates[1:]))
        return (v_new,) + gates_new + aux + (ue_new,)

    # --------------------------------------------------------------- helpers
    def initial_state(self, v, *gates):
        """State tuple (V, *gates, u_e) with u_e solved from V, or
        (V, *gates, aux, u_e) with ``extrapolate`` / ``solve_every``."""
        v = jnp.asarray(v, self.dtype)
        gates = tuple(jnp.asarray(np.broadcast_to(g, self.shape), self.dtype) for g in gates)
        ue = jax.jit(lambda x: self.solve_elliptic(x))(v)
        aux = ((ue, ue, jnp.zeros((), jnp.int32)),) if self.has_aux else ()
        return (v,) + gates + aux + (ue,)

    def gates(self, state):
        """The gate variables of a state (whatever its layout)."""
        return tuple(state[1:-2] if self.has_aux else state[1:-1])

    def elliptic_residual(self, v, ue):
        """Relative residual of div(S grad u_e) = -div(phi s_i grad V) up to a
        constant, min_c |A u_e - b + c 1| / |b| (diagnostic).

        The constant is the part of b outside the range of the discrete
        operator (b is compatible only up to discretisation error); the gauge
        augmentation removes it, see :meth:`compatibility_defect`.  In the
        decoupled scheme the u_e stored in a state was solved from the
        previous V, so pass that V."""
        b = -self.div_k_grad(v, self.k_i)
        r = self.div_k_grad(ue, self.k_s) - b
        r = r - jnp.mean(r)
        return float(jnp.linalg.norm(r) / jnp.maximum(jnp.linalg.norm(b), 1e-300))

    def compatibility_defect(self, v, ue):
        """|c| |1| / |b| for the constant c the gauge augmentation removed from
        b: a measure of the discrete incompatibility of the right-hand side
        (it converges to zero with the grid)."""
        b = -self.div_k_grad(v, self.k_i)
        r = self.div_k_grad(ue, self.k_s) - b
        return float(jnp.abs(jnp.mean(r)) * jnp.sqrt(r.size) / jnp.linalg.norm(b))

    def krylov_iterations(self, v, which="elliptic", precond=None, tol=None):
        """Number of GMRES iterations SciPy needs for the elliptic, parabolic
        or coupled system with right-hand side built from ``v`` (diagnostic,
        runs on the host).  ``precond`` overrides the instance setting."""
        import scipy.sparse.linalg as spla

        old = self.precond
        if precond is not None:
            self.precond = precond
        try:
            n = int(np.prod(self.shape))
            sh = self.shape
            v = jnp.asarray(v, self.dtype)
            if which == "elliptic":
                op, m = jax.jit(self.elliptic_op), jax.jit(self._m_ell)
                b = np.asarray(-self.div_k_grad(v, self.k_i)).ravel()
                size = n
                to = lambda x: jnp.asarray(x.reshape(sh))  # noqa: E731
                fr = lambda y: np.array(y).ravel()  # noqa: E731
            elif which == "parabolic":
                op, m = jax.jit(self._par_op), jax.jit(self._m_par)
                b = np.asarray(v).ravel()
                size = n
                to = lambda x: jnp.asarray(x.reshape(sh))  # noqa: E731
                fr = lambda y: np.array(y).ravel()  # noqa: E731
            else:
                op, m = jax.jit(self._cpl_op), jax.jit(self._m_cpl)
                b = np.concatenate([np.asarray(v).ravel(), np.zeros(n)])
                size = 2 * n
                to = lambda x: (jnp.asarray(x[:n].reshape(sh)), jnp.asarray(x[n:].reshape(sh)))  # noqa: E731
                fr = lambda y: np.concatenate([np.array(y[0]).ravel(), np.array(y[1]).ravel()])  # noqa: E731
            A = spla.LinearOperator((size, size), matvec=lambda x: fr(op(to(x))))
            M = spla.LinearOperator((size, size), matvec=lambda x: fr(m(to(x))))
            count = [0]

            def cb(_):
                count[0] += 1

            spla.gmres(A, b, M=M, rtol=tol or self.tol, atol=0.0, restart=200, maxiter=10,
                       callback=cb, callback_type="pr_norm")
            return count[0]
        finally:
            self.precond = old

    def max_stable_dt(self, n_iter=60, seed=0, safety=0.9):
        """Explicit limit 2/|lambda_max(L_i)| (power iteration).  For the
        explicit decoupled scheme this bounds the bidomain limit, since the
        effective operator L_i - L_i A^-1 L_i lies between L_i and 0."""
        op = jax.jit(lambda u: self.mask * self.l_i(u))
        u = jnp.asarray(np.random.default_rng(seed).standard_normal(self.shape), self.dtype)
        u = u * self.mask
        lam = 0.0
        for _ in range(n_iter):
            y = op(u)
            nrm = float(jnp.linalg.norm(y))
            lam = nrm / float(jnp.linalg.norm(u))
            u = y / nrm
        return safety * 2.0 / lam


def equal_anisotropy_monodomain(sigma_i, sigma_e_over_i):
    """Monodomain tensor sigma_i * lam / (1 + lam) that the bidomain model
    reduces to when sigma_e = lam * sigma_i (equal anisotropy ratios)."""
    lam = float(sigma_e_over_i)
    return np.asarray(sigma_i, float) * lam / (1.0 + lam)
