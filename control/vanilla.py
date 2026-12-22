"""Uncontrolled generation: the reference dynamics."""

import torch

from .base import CONTROLS, BaseControl


@CONTROLS.register("vanilla")
class Vanilla(BaseControl):
    NEEDS = ()

    @torch.no_grad()
    def rollout(self, st, cond):
        x = st.x0
        for i, t in enumerate(st.ts[:-1]):
            x0hat = self.bb.denoiser(x, cond.c, float(t))
            x = self.bb.base_step(st, x, x0hat, i, float(t))
            self._log(step=i, t=float(t), tt=int(self.bb._tt(t)),
                      x0hat_norm=x0hat.flatten(1).norm(dim=1))
        return x, {}
