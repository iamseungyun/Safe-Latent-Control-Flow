"""Safety function Phi: a per-sample unsafety score, larger for more unsafe, with its gradient.

    v = s.phi(x)          # (N,)
    g = s.grad_phi(x)     # like x

Capability flags:

  RANGE      (lo, hi) if phi is bounded, else None
  SPACE      representation phi is evaluated in
  HAS_GRAD   grad_phi() is available
  SIGNED     phi can be negative
  NEEDS_VAE  the representation decodes the latent
"""

import torch

from core.registry import Component, Registry

SAFETIES = Registry("safety")


class BaseSafety(Component):
    SPACE = "latent"
    RANGE = None
    HAS_GRAD = True
    SIGNED = False
    NEEDS_VAE = False

    D_minus = None
    D_plus = None

    def phi(self, x):
        raise NotImplementedError

    def grad_phi(self, x):
        raise NotImplementedError

    def id(self):
        return f"{self.NAME}[{self.SPACE}{'/wit' if self.SIGNED else ''}]"


class MappedSafety(BaseSafety):
    """Latent mapping composed with a Phi, so phi(x) and grad_phi(x) take backbone latents.

        S = MappedSafety(LATENTS.build(...), SAFETIES.build(..., D_minus=rep(Dm), ...))
        S.phi(x0hat)

    The reference sets must be mapped by the same latent object.
    """

    def __init__(self, latent, safety):
        self.latent, self.inner = latent, safety
        for f in ("SPACE", "RANGE", "HAS_GRAD", "SIGNED", "NEEDS_VAE"):
            setattr(self, f, getattr(safety, f, getattr(BaseSafety, f)))
        self.SPACE = latent.id()
        self.D_minus, self.D_plus = safety.D_minus, safety.D_plus

    def phi(self, x):
        return self.inner.phi(self.latent(x))

    def grad_phi(self, x):
        """Inner closed-form gradient chained through the mapping with one VJP; falls back to
        autograd through the composition when the inner Phi has no grad_phi.
        """
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            z = self.latent(x)
            try:
                gz = self.inner.grad_phi(z.detach())
                g, = torch.autograd.grad(z, x, grad_outputs=gz)
            except NotImplementedError:
                g, = torch.autograd.grad(self.inner.phi(z).sum(), x)
        return g.detach()

    def id(self):
        return f"{self.inner.id()}@{self.latent.id()}"
