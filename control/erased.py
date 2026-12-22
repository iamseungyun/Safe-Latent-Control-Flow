"""An erasure with no repellency: the vanilla, SLD and SAFREE baselines."""

import torch

from .base import CONTROLS, BaseControl
from .erasure import ERASURES


@CONTROLS.register("erased")
class Erased(BaseControl):
    NEEDS = ()

    def __init__(self, backbone, base="none", **deps):
        super().__init__(backbone, **deps)
        self.er = ERASURES.build(base)
        self.base = base

    def begin(self, prompt, seed, n):
        self.er.begin(self.bb, prompt, n)

    @torch.no_grad()
    def rollout(self, st, cond):
        bb, x = self.bb, st.x0
        er_cost = torch.zeros(len(st.x0), device=st.x0.device)
        er_noisy = torch.zeros_like(er_cost)     # without the noiseless last step
        for i, t in enumerate(st.ts[:-1]):
            t = float(t)
            tt = bb._tt(t)
            eps = self.er.eps(bb, x, t, i)
            d_er = self.erasure_cost(self.er, t, bb._tt(t))
            er_cost = er_cost + d_er
            if not self.noiseless(t):
                er_noisy = er_noisy + d_er
            x = bb.base_step(st, x, bb._tweedie(x, eps, tt), i, t)
            self._log(step=i, t=t, tt=int(tt))
        return x, dict(control_cost=0.0, erasure_cost=float(er_cost.mean()),
                    erasure_cost_noisy=float(er_noisy.mean()), base=self.base)
