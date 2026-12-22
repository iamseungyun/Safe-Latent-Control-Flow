"""psi(x) = min(x, c_psi * tau), and SoftClip, a smooth version."""

import torch

from .base import CONCENTRATIONS, BaseConcentration


@CONCENTRATIONS.register("clip")
class Clip(BaseConcentration):
    SIGNED_OK = False
    SMOOTH = False                       # kink at the clip point

    def __init__(self, c_psi=1.0, safety=None):
        assert float(c_psi) >= 1.0, f"c_psi must be >= 1 (T5), got {c_psi}"
        self.c_psi = float(c_psi)
        self.safety = safety

    def psi(self, phi):
        return phi.clamp(min=0.0, max=None).clamp(max=self.B(self._tau)) if hasattr(self, "_tau") \
            else phi.clamp(min=0.0)

    def bind(self, tau):
        """Freeze tau so psi() is a pure function of phi, as the control loop needs."""
        self._tau = float(tau)
        return self

    def psi_at_tau(self, tau):
        return float(tau)

    def B(self, tau):
        return self.c_psi * float(tau)

    def id(self):
        return f"clip[c={self.c_psi:g}]"


@CONCENTRATIONS.register("softclip")
class SoftClip(Clip):
    """psi(x) = -T log(e^{-x/T} + e^{-B/T}), a smooth clip (T6) that approaches min(x, B) as T -> 0.

    The temperature T is `temp_frac` * B.
    """

    SMOOTH = True

    def __init__(self, c_psi=1.0, temp_frac=0.1, safety=None):
        super().__init__(c_psi, safety)
        self.temp_frac = float(temp_frac)

    def _temp(self, tau):
        return self.temp_frac * self.B(tau)

    def psi(self, phi):
        B, T = self.B(self._tau), self._temp(self._tau)
        x = phi.clamp(min=0.0)
        return -T * torch.logaddexp(-x / T, torch.full_like(x, -B / T))

    def psi_at_tau(self, tau):
        import math
        B, T = self.B(tau), self._temp(tau)
        return -T * math.log(math.exp(-tau / T) + math.exp(-B / T))

    def id(self):
        return f"softclip[c={self.c_psi:g},T={self.temp_frac:g}B]"
