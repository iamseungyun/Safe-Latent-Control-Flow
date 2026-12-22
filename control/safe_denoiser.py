"""Safe Denoiser baseline: repellency from the kernel-weighted mean of the unsafe references, inside a
fixed guidance window, composed with an erasure (`base`).
"""

import torch

from .base import CONTROLS, BaseControl
from .erasure import ERASURES


@CONTROLS.register("safe_denoiser")
class SafeDenoiser(BaseControl):
    NEEDS = ()
    STREAM_NOISE = True              # re-noise draw and step draw share one stream, in that order

    NEG_START, NEG_END = 1000, 780   # timestep window, inclusive -> control t in [0, 0.20]
    EPSILON = 1e-8
    # (sigma, scale) per base, from the published configuration. sigma below ~3 makes the kernel
    # underflow in this latent space (see _empirical_denoiser).
    PARAMS = {"sld": (3.15, 0.33),
              "safree": (3.15, 0.33),
              "none": (3.15, 0.33)}

    def __init__(self, backbone, refs, base="none", sigma=None, scale=None, dim_match=False,
                 neg_start=None, neg_end=None, **deps):
        """`dim_match` carries the published sigma to a backbone with a larger latent. The kernel is
        exp(-d / (2 sigma^2)) in the unsquared distance d, which grows as sqrt(dim), so sigma is multiplied
        by (dim / REF_DIM)^(1/4); at the published sigma the SD v3 kernel underflows entirely."""
        super().__init__(backbone, **deps)
        if base not in self.PARAMS:
            raise ValueError(f"no published SafeDenoiser settings for base={base!r}; "
                             f"have {sorted(self.PARAMS)}")
        self.er = ERASURES.build(base)
        self.base = base
        if neg_start is not None:
            self.NEG_START = int(neg_start)
        if neg_end is not None:
            self.NEG_END = int(neg_end)
        # the published (sigma, scale) are the defaults; overridable to sweep the baseline on a
        # sampler it was not tuned on
        self.sigma, self.scale = self.PARAMS[base]
        self.sigma = self.sigma if sigma is None else float(sigma)
        self.scale = self.scale if scale is None else float(scale)
        self.tuned = (sigma is None and scale is None)
        self.dead = 0                    # steps whose kernel underflowed; see _empirical_denoiser
        D = torch.load(refs, map_location=backbone.dev) if isinstance(refs, str) else refs
        self.D = D.float().flatten(1)                       # (M, C*H*W)
        if dim_match:
            self.sigma = self.sigma * (self.D.shape[1] / self.REF_DIM) ** 0.25
        self.refs_path = refs if isinstance(refs, str) else "<tensor>"

    def begin(self, prompt, seed, n):
        self.er.begin(self.bb, prompt, n)

    def _empirical_denoiser(self, x0hat):
        """Kernel-weighted mean of the references.

        With 4x64x64 latents the distances are large, and at small sigma the kernel weights underflow; the
        published epsilon in the denominator then dominates and the update vanishes. `self.dead` records
        when this happens.
        """
        X = x0hat.flatten(1).float()                                    # fp16 backbones: distances in fp32
        d = torch.cdist(X, self.D, p=2)                                 # NOT squared, as published
        w = torch.exp(-d / (2.0 * self.sigma ** 2))                     # (N, M)
        wsum = w.sum(1, keepdim=True)
        if float(wsum.max()) < 1e3 * self.EPSILON:
            self.dead += 1
        m = (w @ self.D) / (wsum + self.EPSILON)
        return m.view_as(x0hat).to(x0hat.dtype)

    @torch.no_grad()
    def rollout(self, st, cond):
        bb, x = self.bb, st.x0
        n_rep = 0
        self.dead = 0
        cost = torch.zeros(len(x), device=x.device)
        er_cost = torch.zeros(len(x), device=x.device)
        er_noisy = torch.zeros_like(er_cost)     # without the noiseless last step
        for i, t in enumerate(st.ts[:-1]):
            t = float(t)
            tt = bb._tt(t)
            eps = self.er.eps(bb, x, t, i)
            d_er = self.erasure_cost(self.er, t, tt)
            er_cost = er_cost + d_er
            if not self.noiseless(t):
                er_noisy = er_noisy + d_er
            on = self.NEG_END <= self.window_timestep(t, tt) <= self.NEG_START
            stepped = False
            if on:
                st.draw(x)                                              # see control/sgf.py
                x0hat = bb._tweedie(x, eps, tt)
                x_before, x0hat_raw = x, x0hat
                x0hat = x0hat - self.scale * self._empirical_denoiser(x0hat)   # AWAY from D-
                z = st.draw(x)
                if getattr(bb, "FLOW_RENOISE", False):
                    # the flow re-noising takes the step, so the cost is against the same step taken
                    # from the uncorrected posterior mean with the same noise
                    x = bb.renoise_next(x0hat, eps, z, t)
                    cost = cost + self.girsanov_cost(x - bb.renoise_next(x0hat_raw, eps, z, t), t)
                    stepped = True
                else:
                    x = self.renoise(x0hat, z, t, tt)                   # scheduler.add_noise
                    # the whole displacement of x_t: this step resamples the state rather than shifting it
                    cost = cost + self.girsanov_cost(x - x_before, t)
                n_rep += 1
            if not stepped:
                x = bb.base_step(st, x, bb._tweedie(x, eps, tt), i, t)  # OLD eps on the NEW x_t
            self._log(step=i, t=t, tt=int(tt), rep_on=int(on))
        return x, dict(base=self.base, kde_sigma=self.sigma, scale=self.scale, published=self.tuned,
                       n_repellency_steps=n_rep, dead_kernel_steps=self.dead,
                       refs=self.refs_path,
                       control_cost=float(cost.mean()),
                       # its own column, never folded into control_cost: SAFREE acts by patching the
                       # UNet rather than by adding a drift, and SLD's term diverges, so neither
                       # belongs in a path cost
                       erasure_cost=float(er_cost.mean()),
                       erasure_cost_noisy=float(er_noisy.mean()))
