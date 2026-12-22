"""Stopping rules: the per-sample time sigma after which a sample follows the reference dynamics.

    fired, info = stop.should_stop(out, i, t)

Decided per sample, at the pre-control state.
"""

from core.registry import Component, Registry

STOPPINGS = Registry("stopping")


class BaseStopping(Component):

    def __init__(self, conc, tau, eps, beta, checkpoints=(24, 32, 40), n_steps=50, **kw):
        """`checkpoints`: steps at which the rule may fire.

            [24, 32, 40]                 explicit step indices
            {"first": 20, "every": 2}    every k-th step from `first` to `last` (default: the end)
            "all"                        every step
        """
        self.conc, self.tau, self.eps, self.beta = conc, float(tau), float(eps), float(beta)
        self.n_steps = int(n_steps)
        if checkpoints == "all":
            self.T_stop = tuple(range(self.n_steps))
        elif isinstance(checkpoints, dict):
            first = int(checkpoints.get("first", 0))
            last = int(checkpoints.get("last", self.n_steps - 1))
            every = int(checkpoints.get("every", 1))
            self.T_stop = tuple(range(first, last + 1, max(every, 1)))
        else:
            self.T_stop = tuple(int(i) for i in checkpoints)
        self._T = set(self.T_stop)
        self.delta = conc.delta(self.tau, self.eps)

    def active(self, i):
        return i in self._T

    def should_stop(self, out, i, t):
        raise NotImplementedError

    def _info(self, fired, rule, i, **kw):
        n = fired.numel() if hasattr(fired, "numel") else 1
        frac = float(fired.float().mean()) if hasattr(fired, "float") else float(bool(fired))
        return dict(rule=rule, step=i, n=n, fired=frac, **kw)

    def id(self):
        return f"{self.NAME}[tau={self.tau:g},eps={self.eps:g},T={list(self.T_stop)}]"
