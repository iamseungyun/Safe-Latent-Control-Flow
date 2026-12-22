"""psi(x) = max(x - x0, 0) with x0 = x0_frac * tau, clipped at B. Not differentiable at x0, so it does
not satisfy T6.
"""

import torch

from .base import CONCENTRATIONS, BaseConcentration


@CONCENTRATIONS.register("hinge")
class Hinge(BaseConcentration):
    SIGNED_OK = True                    # ReLU floors a negative Phi at 0
    SMOOTH = False

    def __init__(self, x0_frac=0.5, c_psi=1.0, safety=None):
        assert float(c_psi) >= 1.0, f"c_psi must be >= 1 (T5), got {c_psi}"
        assert 0.0 <= float(x0_frac) < 1.0, "x0 must sit strictly below tau (T4)"
        self.x0_frac, self.c_psi, self.safety = float(x0_frac), float(c_psi), safety

    def _x0(self, tau):
        return self.x0_frac * float(tau)

    def psi(self, phi):
        return (phi - self._x0(self._tau)).clamp(min=0.0, max=self.B(self._tau))

    def bind(self, tau):
        self._tau = float(tau)
        return self

    def psi_at_tau(self, tau):
        return float(tau) - self._x0(tau)

    def B(self, tau):
        return self.c_psi * self.psi_at_tau(tau)

    def id(self):
        return f"hinge[x0={self.x0_frac:g}tau,c={self.c_psi:g}]"
