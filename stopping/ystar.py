"""Stop when the estimated value clears the calibrated threshold y*(t).

    y*(t) = max { y :  y + UCB95( Y - Y_hat | Y_hat <= y, t )  <=  delta }

The curve (columns t, y_star) comes from diag_bias.py and ystar_solve.py. Steps with y_star < 0 are
dropped, and the rule fires only within `tol` of a calibrated t.

`t0` is the earliest stopping time: y*(t) is set to -inf for t < t0, so the rule may
stop only at t >= t0. It is chosen by certify.py, and the deployed value is recorded in the cell's
cert.json. t0 = None (the default) keeps the whole curve.
"""

import os

import numpy as np
import torch

from .base import STOPPINGS, BaseStopping


@STOPPINGS.register("ystar")
class YStar(BaseStopping):

    def __init__(self, conc, tau, eps, beta, curve, scale=1.0, t0=None, tol=0.011, checkpoints="all",
                 **kw):
        super().__init__(conc, tau, eps, beta, checkpoints=checkpoints, **kw)
        if not os.path.exists(curve):
            raise FileNotFoundError(f"{curve} not found (run ystar_solve.py)")
        import pandas as pd
        d = pd.read_csv(curve)
        d = d[d.y_star >= 0]
        self.t0 = None if t0 is None else float(t0)
        if self.t0 is not None:
            d = d[d.t >= self.t0 - float(tol)]
        if not len(d):
            print(f"[ystar] {curve} admits no threshold at any t (t0={self.t0}): the control runs to the end")
        self.ts = d.t.to_numpy(float)
        self.ys = d.y_star.to_numpy(float) * float(scale)
        self.curve, self.scale, self.tol = curve, float(scale), float(tol)

    def y_at(self, t):
        """y*(t), or None when t is not a calibrated step or no threshold exists."""
        if not len(self.ts):
            return None
        k = int(np.argmin(np.abs(self.ts - float(t))))
        return float(self.ys[k]) if abs(self.ts[k] - float(t)) <= self.tol else None

    def should_stop(self, out, i, t):
        y = out.phi_tilde
        thr = self.y_at(t)
        if thr is None:
            fired = torch.zeros_like(y, dtype=torch.bool)
            return fired, self._info(fired, "ystar", i, y_hat=float(y.mean()),
                                     bar=float("nan"), delta=self.delta)
        fired = y <= thr
        return fired, self._info(fired, "ystar", i, y_hat=float(y.mean()), bar=thr,
                                 delta=self.delta)

    def id(self):
        s = f",x{self.scale:g}" if self.scale != 1.0 else ""
        s += f",t0={self.t0:g}" if self.t0 is not None else ""
        return f"ystar[{os.path.basename(os.path.dirname(self.curve))}{s},delta={self.delta:.4g}]"
