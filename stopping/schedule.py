"""State-independent stopping times: `fixed` stops every sample at step `step`, `never` never stops."""

from .base import STOPPINGS, BaseStopping


@STOPPINGS.register("fixed")
class Fixed(BaseStopping):

    def __init__(self, conc, tau, eps, beta, step=32, **kw):
        super().__init__(conc, tau, eps, beta, **kw)
        self.step = int(step)

    def active(self, i):
        return i == self.step

    def should_stop(self, out, i, t):
        return True, self._info(True, "fixed", i, step_fixed=self.step)

    def id(self):
        return f"fixed[step={self.step}]"


@STOPPINGS.register("never")
class Never(BaseStopping):

    def active(self, i):
        return False

    def should_stop(self, out, i, t):
        return False, self._info(False, "never", i)

    def id(self):
        return "never"
