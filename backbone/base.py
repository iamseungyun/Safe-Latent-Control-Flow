"""Backbone interface: the diffusion model a control acts on.

The sampler is exposed as explicit per-step quantities, so a control can modify the clean-sample
estimate between steps. Uncontrolled generation is identical to the corresponding diffusers pipeline.

    encode(prompt, n)               -> Cond      conditioning, batched to n
    init_state(seed, n)             -> State     one generation's noise and time grids
    denoiser(x_t, c, t)             -> x0hat     clean-sample estimate (differentiable)
    denoiser_pair(x_t, c_a, c_b, t) -> two x0hat from one batched call
    eps_branches(x_t, conds, t)     -> raw per-branch outputs, for methods that combine them
    base_step(st, x_t, x0hat, i, t) -> x_next    one reference step from a given x0hat
    step_coeffs(t)                  -> (c0, c1, sigma),  x_next = c0 x0hat + c1 x_t + sigma z
    g2(t)                           -> g(t)^2 dt of the reference process
    u_scale(t)                      -> scale of the optimal drift,  u* = u_scale(t) grad log h
    alpha_bar(t)                    -> cumulative signal level
    decode(x)                       -> list of PIL images

Time runs on two grids: control time t in [0, 1] (0 = noise, 1 = data), which is all a control
sees, and the model's discrete timesteps in descending order.
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np
import torch

from core.registry import Component, Registry

BACKBONES = Registry("backbone")


@dataclass
class Cond:
    """Conditioning, batched to n. `c` is the prompt, `null` the unconditional; a text-channel
    control moves along (null - c)."""
    c: torch.Tensor
    null: torch.Tensor
    extra: dict = field(default_factory=dict)      # backbone-private (pooled embeds, masks, ...)


@dataclass
class State:
    """Noise and time grids for one generation, reproducible from (seed, n).

    By default every step's noise is drawn up front, in the order the diffusers pipeline consumes its
    generator. With `stream=True` the generator stays live so a control can interleave its own draws.
    """
    x0: torch.Tensor                 # (n,C,H,W) initial noise, already scaled by init_noise_sigma
    noise: List[torch.Tensor]        # per-step variance noise; empty when streaming
    ts: np.ndarray                   # control-time grid, (n_steps+1,), 0 -> 1
    timesteps: torch.Tensor          # model timesteps, (n_steps,), descending
    n: int
    seed: Any                        # int, or a list of per-sample seeds
    gen: Optional[torch.Generator] = None    # live stream; set only when streaming

    @property
    def n_steps(self):
        return len(self.ts) - 1

    @property
    def dt(self):
        return float(self.ts[1] - self.ts[0])

    def draw(self, like):
        """One draw from the live stream. Streaming mode only."""
        if self.gen is None:
            raise RuntimeError("State.draw() needs streaming mode: init_state(..., stream=True)")
        return torch.randn(like.shape, generator=self.gen, device=like.device, dtype=like.dtype)

    def step_noise(self, i, like):
        """The i-th step's variance noise, pre-drawn or drawn now."""
        return self.noise[i] if self.noise else self.draw(like)


class BaseBackbone(Component):
    HAS_PAIR = False                 # True if denoiser_pair beats two denoiser calls
    vae = None                       # exposed for the Phi measures that decode
    scaling_factor = 1.0

    def encode(self, prompt, n=1) -> Cond:
        raise NotImplementedError

    def init_state(self, seed, n=1) -> State:
        raise NotImplementedError

    def denoiser(self, x_t, c_emb, t):
        raise NotImplementedError

    def denoiser_pair(self, x_t, c_a, c_b, t):
        """Default: no batched shortcut -- two plain calls. Backbones that can share the
        unconditional pass override this (SD: uncond is conditioning-independent)."""
        return self.denoiser(x_t, c_a, t), self.denoiser(x_t, c_b, t)

    def eps_branches(self, x_t, conds, t):
        raise NotImplementedError

    def base_step(self, st: State, x_t, x0hat, i, t):
        raise NotImplementedError

    def u_scale(self, t):
        """Scale of the optimal drift: u* = u_scale(t) * grad log h.

        For the reverse-time family dx = [f - (1+eta^2)/2 g^2 grad log p] dt + eta g dW, which shares the
        uncontrolled marginals for every eta, the correction is (1+eta^2)/2 * g^2. This equals g2(t) at
        eta = 1, so a fully stochastic backbone need not override it.
        """
        return self.g2(t)

    def g2(self, t):
        """g(t)^2 dt of the reference process; the control cost is ||u||^2 / (2 g2)."""
        raise NotImplementedError

    def step_coeffs(self, t):
        raise NotImplementedError

    def alpha_bar(self, t):
        """abar_t -- the noise level SGF / SafeDenoiser need to evaluate a kernel at time t."""
        raise NotImplementedError

    def decode(self, x1):
        raise NotImplementedError
