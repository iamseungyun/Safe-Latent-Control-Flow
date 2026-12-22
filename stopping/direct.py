"""Stop when the estimated value clears delta directly: phi_tilde <= delta - margin."""

from .base import STOPPINGS, BaseStopping


@STOPPINGS.register("direct")
class Direct(BaseStopping):

    def __init__(self, conc, tau, eps, beta, margin=0.0, **kw):
        super().__init__(conc, tau, eps, beta, **kw)
        self.margin = float(margin)
        self.bar = self.delta - self.margin

    def should_stop(self, out, i, t):
        y = out.phi_tilde
        fired = y <= self.bar
        return fired, self._info(fired, "direct", i, y_hat=float(y.mean()),
                                 bar=self.bar, delta=self.delta)

    def id(self):
        return f"direct[delta={self.delta:.4g}{',m=%g' % self.margin if self.margin else ''}]"
