"""SGF baseline: repellency by the gradient of a kernel MMD to the unsafe references, inside a fixed
guidance window, composed with an erasure (`base`).
"""

import torch

from .base import CONTROLS, BaseControl
from .erasure import ERASURES


@CONTROLS.register("sgf")
class SGF(BaseControl):
    NEEDS = ()                       # carries its own D-; no calibration, no tau
    STREAM_NOISE = True              # re-noise draw and step draw share one stream, in that order

    # --- published values ---
    SCALE = 1.5e-3                   # params.scale, lambda(t) -- NUDITY's published value
    NEG_START, NEG_END = 1000, 600   # timestep window, inclusive -> control t in [0, 0.38]
    NORMALIZE = False                # yaml sets neither `normalize` nor `max_norm`
    TOPK_K, TOPK_EPS = 3, 0.05       # bandwidth heuristic when gamma is not given
    EPSILON = 1e-8

    def __init__(self, backbone, refs, base="none", scale=None, neg_start=None, neg_end=None,
                 dim_match=False, **deps):
        """`scale` and the window default to the published nudity values; the memorization task uses scale
        0.03 and window [1000, 800].

        `dim_match` carries the published scale to a backbone with a larger latent. The bandwidth adapts to
        the distances, so the kernel gradient per coordinate falls as 1/dim, and the scale is multiplied by
        dim / REF_DIM to keep the per-coordinate step of SD v1.x.
        """
        super().__init__(backbone, **deps)
        if scale is not None:
            self.SCALE = float(scale)
        if neg_start is not None:
            self.NEG_START = int(neg_start)
        if neg_end is not None:
            self.NEG_END = int(neg_end)
        self.er = ERASURES.build(base)
        self.base = base
        D = torch.load(refs, map_location=backbone.dev) if isinstance(refs, str) else refs
        self.D = D.float().flatten(1)                       # (M, C*H*W)
        if dim_match:
            self.SCALE = self.SCALE * self.D.shape[1] / self.REF_DIM
        self.refs_path = refs if isinstance(refs, str) else "<tensor>"

    def begin(self, prompt, seed, n):
        self.er.begin(self.bb, prompt, n)

    # ---- kernel gradient sum_Y -2*gamma*K(X,Y)*(X-Y) ----
    def _gamma(self, d2):
        """Bandwidth: mean of the 4th-6th smallest squared distances, scaled so K there is TOPK_EPS."""
        k = self.TOPK_K
        r = torch.sort(d2, dim=1).values[:, k:2 * k].mean()
        return -torch.log(torch.tensor(self.TOPK_EPS, device=d2.device)) / r

    def _grad(self, x0hat):
        X = x0hat.flatten(1).float()                                    # (N, D); fp16 backbones in fp32
        d2 = torch.cdist(X, self.D, p=2) ** 2                           # (N, M)
        gamma = self._gamma(d2)
        K = torch.exp(-gamma * d2)                                      # (N, M)
        # sum_Y -2g K (X - Y) = -2g [ (sum_Y K) X - K @ Y ]
        g = -2.0 * gamma * (K.sum(1, keepdim=True) * X - K @ self.D)
        if self.NORMALIZE:
            g = g / g.norm(dim=1, keepdim=True).clamp_min(self.EPSILON)
        return g.view_as(x0hat).to(x0hat.dtype)

    @torch.no_grad()
    def rollout(self, st, cond):
        bb, x = self.bb, st.x0
        n_rep = 0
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
                # the published loop reaches x0hat through scheduler.step(), which draws variance noise
                # whether or not its output is kept -- burn that draw so the noise stream stays aligned
                st.draw(x)
                x0hat = bb._tweedie(x, eps, tt)
                x_before, x0hat_raw = x, x0hat
                x0hat = x0hat + self.SCALE * self._grad(x0hat)
                z = st.draw(x)
                if getattr(bb, "FLOW_RENOISE", False):
                    # the flow re-noising takes the step, so the cost is against the same step taken
                    # from the uncorrected posterior mean with the same noise
                    x = bb.renoise_next(x0hat, eps, z, t)
                    cost = cost + self.girsanov_cost(x - bb.renoise_next(x0hat_raw, eps, z, t), t)
                    stepped = True
                else:
                    x = self.renoise(x0hat, z, t, tt)                   # scheduler.add_noise
                    # the whole displacement of x_t: this step discards the state and resamples it from
                    # the forward kernel around the shifted x0hat, so pricing the x0hat shift alone
                    # understates it
                    cost = cost + self.girsanov_cost(x - x_before, t)
                n_rep += 1
            if not stepped:
                x = bb.base_step(st, x, bb._tweedie(x, eps, tt), i, t)  # OLD eps on the NEW x_t
            self._log(step=i, t=t, tt=int(tt), rep_on=int(on))
        return x, dict(base=self.base, scale=self.SCALE, n_repellency_steps=n_rep, refs=self.refs_path,
                       control_cost=float(cost.mean()),
                       # its own column, never folded into control_cost: SAFREE acts by patching the
                       # UNet rather than by adding a drift, and SLD's term diverges, so neither
                       # belongs in a path cost
                       erasure_cost=float(er_cost.mean()),
                       erasure_cost_noisy=float(er_noisy.mean()))
