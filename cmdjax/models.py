"""Cardiac reaction kinetics.

A model is any object with

* ``diffusion``: diffusion coefficient of the first (voltage) variable,
* ``reaction(state) -> tuple``: time derivatives of the reaction part for each
  variable (``state`` is a tuple of arrays, voltage first),
* ``names``: variable names.

Only the first variable diffuses, as in eqs. (3.1) and (4.1) of the thesis.
Point-wise functions are evaluated directly (no look-up tables): on a GPU a
``tanh``/``exp`` is cheaper than a gather from a table.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


def heaviside(x):
    return jnp.where(x >= 0, 1.0, 0.0).astype(x.dtype)


@dataclass(frozen=True)
class Karma:
    """Two-variable Karma (1994) model, eqs. (3.1)-(3.5).

    Defaults are Table 4.1 of the thesis.  ``sigmoid_k`` replaces the
    Heaviside in g(E, n) by (1 + tanh(k (E - En)))/2 as in eq. (4.11); set it
    to ``None`` to use the plain Heaviside.
    """

    tau_e: float = 2.5
    tau_n: float = 200.0
    gamma: float = 1.171
    e_h: float = 1.75
    e_n: float = 1.0
    e_star: float = 1.5414
    re: float = 0.8
    m: float = 4.0
    sigmoid_k: float | None = 10.0

    names = ("E", "n")

    @property
    def diffusion(self):
        return self.gamma

    def reaction(self, state):
        e, n = state
        h = (1.0 - jnp.tanh(e - self.e_h)) * e * e / 2.0
        f = -e + (self.e_star - n**self.m) * h
        if self.sigmoid_k is None:
            s = heaviside(e - self.e_n)
        else:
            s = 0.5 * (1.0 + jnp.tanh(self.sigmoid_k * (e - self.e_n)))
        em = jnp.exp(-self.re)
        r = (1.0 - (1.0 - em) * n) / (1.0 - em)
        g = r * s - (1.0 - s) * n
        return f / self.tau_e, g / self.tau_n


@dataclass(frozen=True)
class MinimalVentricular:
    """Bueno-Orovio, Cherry & Fenton (2008) minimal ventricular model, eq. (4.1).

    Defaults: the EPI column of Table 1 of Bueno-Orovio et al. (2008), with
    ``u_so = 0.55`` and ``u_s = 1.15`` as used in the thesis (Sec. 4.3).
    ``diffusion`` is 1 (the thesis uses D~ = identity on x in [0, 200]).
    """

    diffusion: float = 1.0
    u_o: float = 0.0
    u_u: float = 1.55
    theta_v: float = 0.3
    theta_w: float = 0.13
    theta_v_minus: float = 0.006
    theta_o: float = 0.006
    tau_v1_minus: float = 60.0
    tau_v2_minus: float = 1150.0
    tau_v_plus: float = 1.4506
    tau_w1_minus: float = 60.0
    tau_w2_minus: float = 15.0
    k_w_minus: float = 65.0
    u_w_minus: float = 0.03
    tau_w_plus: float = 200.0
    tau_fi: float = 0.11
    tau_o1: float = 400.0
    tau_o2: float = 6.0
    tau_so1: float = 30.0181
    tau_so2: float = 0.9957
    k_so: float = 2.0458
    u_so: float = 0.55
    tau_s1: float = 2.7342
    tau_s2: float = 16.0
    k_s: float = 2.0994
    u_s: float = 1.15
    tau_si: float = 1.8875
    tau_w_inf: float = 0.07
    w_inf_star: float = 0.94

    names = ("u", "v", "w", "s")

    def reaction(self, state):
        u, v, w, s = state
        p = self
        hv = heaviside(u - p.theta_v)
        hw = heaviside(u - p.theta_w)
        hvm = heaviside(u - p.theta_v_minus)
        ho = heaviside(u - p.theta_o)

        tau_v_minus = (1.0 - hvm) * p.tau_v1_minus + hvm * p.tau_v2_minus
        tau_w_minus = p.tau_w1_minus + (p.tau_w2_minus - p.tau_w1_minus) * (
            1.0 + jnp.tanh(p.k_w_minus * (u - p.u_w_minus))) / 2.0
        tau_so = p.tau_so1 + (p.tau_so2 - p.tau_so1) * (1.0 + jnp.tanh(p.k_so * (u - p.u_so))) / 2.0
        tau_s = (1.0 - hw) * p.tau_s1 + hw * p.tau_s2
        tau_o = (1.0 - ho) * p.tau_o1 + ho * p.tau_o2
        v_inf = 1.0 - hvm
        w_inf = (1.0 - ho) * (1.0 - u / p.tau_w_inf) + ho * p.w_inf_star

        j_fi = -v * hv * (u - p.theta_v) * (p.u_u - u) / p.tau_fi
        j_so = (u - p.u_o) * (1.0 - hw) / tau_o + hw / tau_so
        j_si = -hw * w * s / p.tau_si

        du = -(j_fi + j_so + j_si)
        dv = (1.0 - hv) * (v_inf - v) / tau_v_minus - hv * v / p.tau_v_plus
        dw = (1.0 - hw) * (w_inf - w) / tau_w_minus - hw * w / p.tau_w_plus
        ds = ((1.0 + jnp.tanh(p.k_s * (u - p.u_s))) / 2.0 - s) / tau_s
        return du, dv, dw, ds
