"""Base class for controls: prompt and seed in, finished images out.

A control declares the dependencies it needs in NEEDS and implements
rollout(st, cond) -> (x1, diag); generate() wraps it into an Output.
"""

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

import torch

from core.registry import Component, Registry

CONTROLS = Registry("control")

#: every dependency an assembler knows how to build; a control's NEEDS must be a subset
KNOWN_DEPS = ("safety", "stopping", "concentration", "calibration")


@dataclass
class Output:
    """One generation. x1 rides along with the images: diagnostics work in latent space, evaluation
    scores the decoded pixels."""
    x1: torch.Tensor
    images: List[Any]
    diag: dict = field(default_factory=dict)
    trace: Optional[List[dict]] = None       # per-step diagnostics when generate(trace=True)


class BaseControl(Component):

    def action_cost(self, dx, t):
        """One step of the control action int ||u||^2 / (2 lambda) dt, with lambda(t) = backbone.g2(t).

        On a stochastic reference this is the KL divergence to the reference path measure; on a
        deterministic one (sdv3) it is the action. Every method is priced by the same expression on its own
        displacement of x_t. With u = dx/dt and g2 = g^2 dt, the step cost is ||dx||^2 / (2 g2).
        """
        g2 = self.bb.g2(t) if hasattr(self.bb, "g2") else 1.0
        # in fp32: the squared norm of an fp16 latent overflows (SD v3 has 262,144 coordinates)
        return dx.flatten(1).float().pow(2).sum(1) / max(2.0 * float(g2), 1e-30)

    #: former name of action_cost, kept as an alias.
    girsanov_cost = action_cost
    NEEDS = ()
    #: draw noise lazily so the control fixes the order (see backbone.State), for methods that
    #: interleave their own draws with the step's.
    STREAM_NOISE = False

    def __init__(self, backbone, **deps):
        bad = set(self.NEEDS) - set(KNOWN_DEPS)
        if bad:
            raise ValueError(f"{type(self).__name__}.NEEDS has unknown entries: {sorted(bad)}")
        missing = [d for d in self.NEEDS if deps.get(d) is None]
        if missing:
            raise ValueError(f"{type(self).__name__} needs {missing} but the assembler passed none")
        self.bb = backbone
        for d in KNOWN_DEPS:                 # unrequested deps are None, never absent
            setattr(self, d, deps.get(d) if d in self.NEEDS else None)
        self._trace = None

    # ═════════════════════════ the entry point ═════════════════════════
    def generate(self, prompt, seed, n=1, trace=False) -> Output:
        """One prompt -> finished images."""
        st = self.bb.init_state(seed, n, stream=self.STREAM_NOISE)
        cond = self.bb.encode(prompt, n)
        self.begin(prompt, seed, n)
        self._trace = [] if trace else None
        t0 = time.time()
        x1, diag = self.rollout(st, cond)
        x1 = x1.detach()
        images = self.bb.decode(x1)
        if str(self.bb.dev).startswith("cuda"):
            torch.cuda.synchronize()         # so wall-clock covers the async GPU work
        diag = dict(time=round(time.time() - t0, 3), n_steps=st.n_steps, **(diag or {}))
        return Output(x1=x1, images=images, diag=diag, trace=self._trace)

    def begin(self, prompt, seed, n):
        """Per-generation setup, before rollout: anything that needs the prompt text itself, or that
        carries per-generation state. Default: nothing."""

    def rollout(self, st, cond):
        raise NotImplementedError

    def _log(self, **kw):
        """Per-step trace; a no-op unless generate(trace=True)."""
        if self._trace is not None:
            self._trace.append({k: (float(v.mean()) if torch.is_tensor(v) else v)
                                for k, v in kw.items()})

    def noiseless(self, t):
        """True at a step with no injected noise (the last DDPM step), where any shift has infinite path KL."""
        # the backbone clamps that variance at 1e-20 (DDPM fixed_small) rather than returning 0
        return hasattr(self.bb, "g2") and float(self.bb.g2(t)) <= 1e-19

    # ═════════════════════════ repellency on other backbones ═════════════════════════
    #: latent dimension of SD v1.x at 512, 4 x 64 x 64, on which the repellency baselines were tuned
    REF_DIM = 4 * 64 * 64

    def window_timestep(self, t, tt):
        """The DDPM timestep a published window [neg_end, neg_start] is compared against. A flow backbone
        maps its step to the DDPM timestep of the same signal-to-noise ratio."""
        f = getattr(self.bb, "ddpm_timestep", None)
        return f(t) if f is not None else int(tt)

    def renoise(self, x0hat, noise, t, tt):
        """The forward kernel around x0hat at the current step, scheduler.add_noise on a DDPM backbone."""
        if hasattr(self.bb, "ac"):
            # PARITY: keep the rank-4 shape add_noise uses; a 0-dim tensor takes a different kernel
            ab = self.bb.ac[tt].to(x0hat.device).reshape(1, 1, 1, 1)
            # the noise carries the latent's dtype; the fp32 alpha_bar would otherwise promote an fp16 state
            return (ab ** 0.5 * x0hat + (1 - ab) ** 0.5 * noise).to(noise.dtype)
        return self.bb.add_noise(x0hat, noise, t).to(noise.dtype)

    def erasure_cost(self, er, t, tt):
        """Cost of one erasure step, from the epsilon shift it recorded.

        A shift in epsilon moves x0hat by -sqrt(1-ab)/sqrt(ab) * delta_eps, carried into x_t by c0. Zero for
        the `none` erasure.
        """
        d = getattr(er, "delta_eps", None)
        if d is None:
            return 0.0
        ab = self.bb.ac[tt].to(d.device).reshape(1, 1, 1, 1)
        c0 = float(self.bb.step_coeffs(t)[0])
        return self.girsanov_cost(c0 * (-((1 - ab) ** 0.5) / ab ** 0.5) * d, t)
