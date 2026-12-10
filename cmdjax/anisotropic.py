"""3-D CMD with rotational anisotropy and a phase field
(Rodriguez-Padilla & Olmos-Liceaga, IJMSSC 9(4) 2018, Secs. 3.3-3.4).

Diffusion tensor (eqs. 17-18), fibre angle rotating linearly through the
wall thickness S = z1 - z0:

    D = [[D11, D12, 0], [D12, D22, 0], [0, 0, Dt]],
    D11 = Dp cos^2(th) + Dn sin^2(th),   D22 = Dp sin^2(th) + Dn cos^2(th),
    D12 = (Dp - Dn) cos(th) sin(th),     th(z) = -dth/2 + (z - z0) dth / S,

with Dp, Dn, Dt the diffusivities parallel, perpendicular and transmural to
the fibres.  Irregular tissue is embedded in the box with a phase field phi
(1 inside, 0 outside, smooth interface) and the equation solved is (eq. 22)

    E_t = (1/phi) div(phi D grad E) + f(E, n)/tau_E,

which imposes n . (D grad E) = 0 on the tissue surface implicitly.  Because
D depends on z only and D_{i3} = 0 for i in {x, y}, the divergence expands to

    phi_x (D11 E_x + D12 E_y) + phi_y (D12 E_x + D22 E_y) + phi_z Dt E_z
      + phi (D11 E_xx + 2 D12 E_xy + D22 E_yy + Dt E_zz).

This is eq. (23) plus the ``phi_z Dt E_z`` term, which vanishes for the
paper's cylinder (phi independent of z) but is needed for general shapes.
Every derivative is a windowed Chebyshev-multidomain product (D1 or D2 per
subdomain), E_xy = Dx(Dy E).  Time stepping is explicit Euler (CMD); the
mixed terms rule out ADI, as noted in the paper.  Points with phi below
``phi_min`` (0.005 in the paper) are not updated.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .integrators import Simulation


def cylinder_phase_field(x, y, center, radius, width):
    """Phase field of a vertical cylinder: 1/2 (1 - tanh((r - R)/width)).

    This tanh profile is the equilibrium shape of the phase-field equation
    used by Fenton et al. (2005); ``width`` sets the interface thickness
    (take it about 2-3 grid spacings)."""
    r = np.hypot(x - center[0], y - center[1])
    return 0.5 * (1.0 - np.tanh((r - radius) / width))


class AnisotropicCMD(Simulation):
    """Explicit CMD for the phase-field, rotationally anisotropic problem.

    Parameters
    ----------
    grids : three :class:`~cmdjax.multidomain.Grid1D` (x, y, z).
    model : reaction model (``model.diffusion`` is ignored here).
    dt : time step.
    d_par, d_perp, d_trans : Dp, Dn, Dt above.
    delta_theta_deg : total fibre rotation through the wall (120 in the paper).
    phi : phase field on the *interior* grid (shape ``sim.shape``), or None
        for phi = 1 (a full anisotropic box).
    phi_min : points with phi < phi_min are frozen.
    """

    def __init__(self, grids, model, dt, d_par, d_perp, d_trans, delta_theta_deg=120.0,
                 phi=None, phi_min=0.005, dtype=None):
        if len(grids) != 3:
            raise ValueError("AnisotropicCMD needs three grids (x, y, z)")
        super().__init__(grids, model, dt, method="cmd", dtype=dtype)
        self._d1 = [g.ops_d1(self.dtype) for g in self.grids]
        gz = self.grids[2]
        z = gz.x_interior
        th = np.deg2rad(delta_theta_deg) * (-0.5 + (z - gz.a) / (gz.b - gz.a))
        c, s = np.cos(th), np.sin(th)
        as_z = lambda a: jnp.asarray(a, self.dtype)[None, None, :]  # noqa: E731
        self.d11 = as_z(d_par * c**2 + d_perp * s**2)
        self.d22 = as_z(d_par * s**2 + d_perp * c**2)
        self.d12 = as_z((d_par - d_perp) * c * s)
        self.d33 = float(d_trans)
        self.theta = th

        if phi is None:
            phi = np.ones(self.shape)
        phi = jnp.asarray(np.broadcast_to(phi, self.shape), self.dtype)
        self.mask = (phi >= phi_min).astype(self.dtype)
        self.phi = phi
        self.inv_phi = self.mask / jnp.maximum(phi, phi_min)
        self.phi_grad = tuple(d1(phi, ax) for ax, d1 in enumerate(self._d1))

    def diffusion_term(self, e):
        """(1/phi) div(phi D grad E) at the interior points."""
        dx, dy, dz = self._d1
        d2x, d2y, d2z = self._d2
        ex, ey, ez = dx(e, 0), dy(e, 1), dz(e, 2)
        exy = dx(ey, 0)
        px, py, pz = self.phi_grad
        d11, d22, d12, d33 = self.d11, self.d22, self.d12, self.d33
        div = (px * (d11 * ex + d12 * ey) + py * (d12 * ex + d22 * ey) + pz * d33 * ez
               + self.phi * (d11 * d2x(e, 0) + 2.0 * d12 * exy + d22 * d2y(e, 1)
                             + d33 * d2z(e, 2)))
        return div * self.inv_phi

    def _step(self, state):
        dt = self.dt
        rates = self.model.reaction(state)
        e = state[0]
        e_new = e + dt * self.mask * (self.diffusion_term(e) + rates[0])
        gates = tuple(s + dt * self.mask * r for s, r in zip(state[1:], rates[1:]))
        return (e_new,) + gates
