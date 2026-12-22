"""Exponential concentration functions, clipped at B.

    exp         psi(x) = e^{s x}
    shift_exp   psi(x) = (e^{s x} - e^{s x0})_+     zero below x0 = x0_frac * tau
"""

import math

import torch

from .base import CONCENTRATIONS, BaseConcentration


@CONCENTRATIONS.register("exp")
class Exponential(BaseConcentration):
    SIGNED_OK = True                    # e^{sx} > 0 for any x
    SMOOTH = True
    NEEDS_TILT = True

    def __init__(self, s=1.0, c_psi=1.0, safety=None):
        assert float(c_psi) >= 1.0, f"c_psi must be >= 1 (T5), got {c_psi}"
        self.s, self.c_psi, self.safety = float(s), float(c_psi), safety

    def psi(self, phi):
        return torch.exp(self.s * phi).clamp(max=self.B(self._tau))

    def bind(self, tau):
        self._tau = float(tau)
        return self

    def psi_at_tau(self, tau):
        return math.exp(self.s * float(tau))

    def B(self, tau):
        return self.c_psi * self.psi_at_tau(tau)

    def id(self):
        return f"exp[s={self.s:g},c={self.c_psi:g}]"


@CONCENTRATIONS.register("shift_exp")
class ShiftedExponential(Exponential):
    """(e^{s x} - e^{s x0})_+ with x0 = x0_frac * tau. The defaults s=5, x0_frac=0.5, c_psi=10 are the
    reported operating point.
    """

    def __init__(self, s=5.0, c_psi=10.0, x0_frac=0.5, safety=None):
        # the shipped operating point. `exp` keeps the generic (1, 1) defaults; this family is the
        # one every reported cell uses, so its defaults are those values rather than placeholders.
        super().__init__(s, c_psi, safety)
        self.x0_frac = float(x0_frac)
        assert 0.0 <= self.x0_frac < 1.0, "x0 must sit strictly below tau (T4)"

    def _x0(self, tau):
        return self.x0_frac * float(tau)

    def psi(self, phi):
        t = self._tau
        return (torch.exp(self.s * phi) - math.exp(self.s * self._x0(t))
                ).clamp(min=0.0, max=self.B(t))

    def psi_at_tau(self, tau):
        return math.exp(self.s * float(tau)) - math.exp(self.s * self._x0(tau))

    def id(self):
        return f"shift_exp[s={self.s:g},x0={self.x0_frac:g}tau,c={self.c_psi:g}]"
