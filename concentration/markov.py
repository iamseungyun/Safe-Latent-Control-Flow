"""psi(x) = x on [0, phi_max]: Markov's inequality on Phi itself, with B the range Phi declares."""

from .base import CONCENTRATIONS, BaseConcentration


@CONCENTRATIONS.register("markov")
class Markov(BaseConcentration):
    SIGNED_OK = False
    SMOOTH = True

    def __init__(self, phi_max=None, safety=None):
        self.safety = safety
        if phi_max is None:
            rng = getattr(safety, "RANGE", None)
            phi_max = rng[1] if rng else 1.0
        self.phi_max = float(phi_max)

    def psi(self, phi):
        return phi.clamp(0.0, self.phi_max)              # T3: psi <= B = phi_max, by construction

    def bind(self, tau):
        self._tau = float(tau)
        return self

    def psi_at_tau(self, tau):
        return float(min(max(tau, 0.0), self.phi_max))

    def B(self, tau):
        return self.phi_max

    def id(self):
        return f"markov[B={self.phi_max:g}]"
