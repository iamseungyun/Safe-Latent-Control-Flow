"""Concentration functions psi: the transform of Phi that Markov's inequality is applied to.

    P(Phi > tau) <= E[psi(Phi)] / psi(tau),    delta = eps * psi(tau)

Conditions a psi must satisfy, checked at assembly:

    T2  psi >= 0            Markov's inequality applies
    T3  psi <= B < inf      bounded range
    T4  psi(tau) > 0        the bound is not vacuous
    T5  B >= psi(tau)       clipping preserves T4
    T6  psi in C^3          needed only by the Taylor error estimate

B = c_psi * psi(tau) for every family except `markov`, whose B is Phi's range.
"""

import math

from core.registry import Component, Registry

CONCENTRATIONS = Registry("concentration")


class BaseConcentration(Component):
    SIGNED_OK = False        # can this psi accept a Phi that goes negative?
    SMOOTH = False           # C^3, i.e. the Taylor error path is available
    NEEDS_TILT = False       # does it carry a fitted tilt parameter (exponential family)?

    def psi(self, phi):
        """Phi -> phi_tilde, non-negative and bounded by B."""
        raise NotImplementedError

    def psi_at_tau(self, tau):
        raise NotImplementedError

    def B(self, tau):
        raise NotImplementedError

    def delta(self, tau, eps):
        return float(eps) * self.psi_at_tau(tau)

    def kappa(self, beta, tau):
        """(1 - e^{-beta B}) / B, the chord of e^{-beta z} over [0, B].

        Raises for B <= 0, which means psi(tau) = 0 at the selected tau.
        """
        B = self.B(tau)
        if B <= 0:
            raise ValueError(
                f"B={B:g} <= 0 at tau={tau:g}: psi(tau)=0 makes the Markov step vacuous (T4). "
                f"A signed Phi needs a shifted psi (ReLU(x - tau0), tau0 < tau) or a Phi whose "
                f"selected tau is positive.")
        return -math.expm1(-float(beta) * B) / B

    def beta_floor(self, tau, target=3.0):
        """beta below which kappa*delta decreases with beta."""
        return target / self.B(tau)

    def check(self, tau, safety=None):
        """Check the conditions above at assembly time."""
        if safety is not None and getattr(safety, "SIGNED", False) and not self.SIGNED_OK:
            raise ValueError(f"{self.NAME} needs psi >= 0 but {safety.id()} can be negative (T2)")
        if self.psi_at_tau(tau) <= 0:
            raise ValueError(f"psi(tau)=0 at tau={tau:g}: the Markov bound is vacuous (T4)")
        if self.B(tau) < self.psi_at_tau(tau):
            raise ValueError(f"B={self.B(tau):g} < psi(tau)={self.psi_at_tau(tau):g}: "
                             f"clipping breaks T4 (T5)")
        return self

    def report(self, tau, eps, beta):
        d, K = self.delta(tau, eps), self.kappa(beta, tau)
        B = self.B(tau)
        return dict(psi=self.id(), tau=tau, eps=eps, beta=beta, B=B, beta_B=beta * B,
                    psi_tau=self.psi_at_tau(tau), delta=d, kappa=K, kappa_delta=K * d,
                    beta_floor=self.beta_floor(tau))

    def id(self):
        return self.NAME
