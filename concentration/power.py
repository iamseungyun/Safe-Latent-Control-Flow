"""psi(x) = x^p, clipped at B = c_psi * tau^p."""

from .base import CONCENTRATIONS, BaseConcentration


@CONCENTRATIONS.register("power")
class Power(BaseConcentration):
    SIGNED_OK = False
    SMOOTH = True                       # C^inf away from 0 for p >= 3; the clip adds a kink

    def __init__(self, p=2.0, c_psi=1.0, safety=None):
        assert float(c_psi) >= 1.0, f"c_psi must be >= 1 (T5), got {c_psi}"
        self.p, self.c_psi, self.safety = float(p), float(c_psi), safety

    def psi(self, phi):
        return phi.clamp(min=0.0).pow(self.p).clamp(max=self.B(self._tau))

    def bind(self, tau):
        self._tau = float(tau)
        return self

    def psi_at_tau(self, tau):
        return float(tau) ** self.p

    def B(self, tau):
        return self.c_psi * float(tau) ** self.p

    def id(self):
        return f"power[p={self.p:g},c={self.c_psi:g}]"
