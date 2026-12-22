"""Stable Diffusion v3 (medium), a rectified-flow model sampled with its deterministic Euler ODE.

    x_s = (1 - s) x_0 + s eps,    s: 1 -> 0,    the transformer predicts v = eps - x_0
    x0hat = x_s - s v,    epshat = x_s + (1 - s) v,    x_s' = (1 - s') x0hat + s' epshat

The reference is deterministic, so the control cost is an action, int ||u||^2 / (2 lambda(t)) dt,
rather than a KL divergence. `gain` selects lambda(t): "sigma2" (s'^2, matching the diffusion
backbones' g^2 so that beta*B carries over), "sigma_dsigma" (s (s - s')), or a constant. The T5 text
encoder is off by default (`t5=True` enables it; it is 9 GB in fp16).
"""

import numpy as np
import torch

from .base import BACKBONES, BaseBackbone, Cond, State


@BACKBONES.register("sdv3")
class SDv3Backbone(BaseBackbone):
    HAS_PAIR = True

    def __init__(self, model_id="stabilityai/stable-diffusion-3-medium-diffusers", steps=50,
                 guidance=7.0, size=1024, device="cuda", dtype="fp16", gain="sigma2", t5=False):
        from diffusers import StableDiffusion3Pipeline

        self.dev = device
        self.steps, self.guidance, self.size = int(steps), float(guidance), int(size)
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        self.gain = gain if isinstance(gain, str) else float(gain)

        kw = {} if t5 else {"text_encoder_3": None, "tokenizer_3": None}
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_id, torch_dtype=self.dtype, **kw).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.transformer.eval()
        self.vae = self.pipe.vae
        self.scaling_factor = self.vae.config.scaling_factor
        self.shift_factor = getattr(self.vae.config, "shift_factor", 0.0) or 0.0
        self.channels = self.pipe.transformer.config.in_channels

        self.sched = self.pipe.scheduler
        self.sched.set_timesteps(self.steps, device=device)
        self.timesteps = self.sched.timesteps                       # descending, = sigma * 1000
        self.sigmas = self.sched.sigmas.to(device).float()          # (steps+1,), 1 -> 0
        self.ts = np.linspace(0.0, 1.0, self.steps + 1)
        self._coef = {}
        self._pool = {}                     # data_ptr(embedding) -> pooled projection
        self._null, self._null_pool = self._encode_text("")

    # ═════════════════════════ conditioning ═════════════════════════
    def _encode_text(self, text, n=1):
        pe, pooled = self._encode_raw(text, n)
        self._pool[pe.data_ptr()] = pooled
        return pe, pooled

    def _encode_raw(self, text, n=1):
        pe, _, pooled, _ = self.pipe.encode_prompt(
            prompt=text, prompt_2=text, prompt_3=text, device=self.dev,
            num_images_per_prompt=n, do_classifier_free_guidance=False)
        return pe, pooled

    def encode(self, prompt, n=1) -> Cond:
        c, pooled = self._encode_text(prompt, n)
        null = self._null.expand(n, -1, -1)
        self._pool[null.data_ptr()] = self._null_pool
        return Cond(c=c, null=null, extra={"pooled": pooled, "null_pooled": self._null_pool})

    def _pool_for(self, emb, n):
        """The pooled projection that goes with an embedding. A text-channel control may hand back a
        MOVED embedding, which is no longer in the registry; that falls back to the unconditional
        pool, the same default the null branch uses."""
        p = self._pool.get(emb.data_ptr(), self._null_pool)
        return p.expand(n, -1) if p.shape[0] == 1 else p[:n]

    # ═════════════════════════ deterministic randomness ═════════════════════════
    def init_state(self, seed, n=1, stream=False) -> State:
        side = self.size // 8
        shape = (n, self.channels, side, side)
        gen = lambda s: torch.Generator(device=self.dev).manual_seed(int(s))
        if isinstance(seed, (list, tuple)):
            assert not stream and len(seed) == n
            gs = [gen(s) for s in seed]
            draw = lambda: torch.cat([torch.randn((1, self.channels, side, side), generator=g,
                                                  device=self.dev) for g in gs])
            g = None
        else:
            g = gen(seed)
            draw = lambda: torch.randn(shape, generator=g, device=self.dev)
        x0 = draw()                                    # flow matching starts at sigma = 1
        noise = [] if stream else [draw().to(self.dtype) for _ in range(self.steps)]
        return State(x0=x0.to(self.dtype), noise=noise, ts=self.ts, timesteps=self.timesteps,
                     n=n, seed=seed, gen=g if stream else None)

    # ═════════════════════════ time mapping ═════════════════════════
    def _idx(self, t):
        return min(int(round(float(t) * self.steps)), self.steps - 1)

    def _tt(self, t):
        return self.timesteps[self._idx(t)]

    def sigma_at(self, t):
        return float(self.sigmas[self._idx(t)])

    # ═════════════════════════ denoiser ═════════════════════════
    def _v(self, x_t, embs, pools, tt):
        n = x_t.shape[0]
        out = self.pipe.transformer(
            hidden_states=torch.cat([x_t] * len(embs)).to(self.dtype),
            timestep=tt.expand(n * len(embs)).to(self.dtype),
            encoder_hidden_states=torch.cat(embs).to(self.dtype),
            pooled_projections=torch.cat(pools).to(self.dtype),
            return_dict=False)[0].float()
        return [out[k * n:(k + 1) * n] for k in range(len(embs))]

    def eps_branches(self, x_t, conds, t, null=None):
        """Velocity branches, in eps units: the tree's callers treat the output as the model's
        noise-space prediction, and for a rectified flow that is eps_hat = x + (1-s) v."""
        n = x_t.shape[0]
        u = (self._null if null is None else null).expand(n, -1, -1)
        embs = [u] + list(conds)
        pools = [self._null_pool.expand(n, -1)] + [self._pool_for(c, n) for c in conds]
        vs = self._v(x_t, embs, pools, self._tt(t))
        s = self.sigma_at(t)
        eps = [x_t + (1 - s) * v for v in vs]
        return eps[0], eps[1:]

    def _v_cfg(self, x_t, conds, t):
        n = x_t.shape[0]
        embs = [self._null.expand(n, -1, -1)] + list(conds)
        pools = [self._null_pool.expand(n, -1)] + [self._pool_for(c, n) for c in conds]
        vs = self._v(x_t, embs, pools, self._tt(t))
        vu = vs[0]
        return [vu + self.guidance * (v - vu) for v in vs[1:]]

    def _x0_from_v(self, x_t, v, t):
        return x_t - self.sigma_at(t) * v

    def denoiser(self, x_t, c_emb, t):
        return self._x0_from_v(x_t, self._v_cfg(x_t, [c_emb], t)[0], t)

    def denoiser_pair(self, x_t, c_a, c_b, t):
        va, vb = self._v_cfg(x_t, [c_a, c_b], t)
        return self._x0_from_v(x_t, va, t), self._x0_from_v(x_t, vb, t)

    def _tweedie(self, x_t, eps, tt):
        """eps -> x0hat for the interpolant: x = (1-s) x0 + s eps."""
        i = int((self.timesteps == tt).nonzero()[0]) if torch.is_tensor(tt) else int(tt)
        s = float(self.sigmas[i])
        return (x_t - s * eps) / (1 - s) if s < 1 else x_t * 0

    # ═════════════════════════ reference dynamics ═════════════════════════
    def alpha_bar(self, t):
        s = self.sigma_at(t)
        return torch.tensor((1 - s) ** 2 / ((1 - s) ** 2 + s ** 2), device=self.dev)

    def step_coeffs(self, t):
        """(c0, c1, 0):  x_next = c0 x0hat + c1 x_t."""
        i = self._idx(t)
        if i not in self._coef:
            s, sp = float(self.sigmas[i]), float(self.sigmas[i + 1])
            c1 = sp / s if s > 0 else 0.0
            c0 = (1 - sp) - c1 * (1 - s)
            self._coef[i] = (c0, c1, 0.0)
        return self._coef[i]

    def g2(self, t):
        """lambda(t), the metric the control action is priced in: u* = lambda grad log h and
        cost = ||dx||^2 / (2 lambda)."""
        i = self._idx(t)
        s, sp = float(self.sigmas[i]), float(self.sigmas[i + 1])
        if self.gain == "sigma2":
            return sp ** 2                       # matches the diffusion backbones' g^2, so beta*B carries over
        if self.gain == "sigma_dsigma":
            return s * (s - sp)                  # vanishes with the step size, like a true dt term
        return float(self.gain)

    def base_step(self, st: State, x_t, x0hat, i, t):
        c0, c1, _ = self.step_coeffs(t)
        return c0 * x0hat + c1 * x_t

    # ═════════════════════════ for DDPM-tuned baselines ═════════════════════════
    #: alpha_bar of the SD v1.x / SDXL training schedule (scaled linear, beta 0.00085 -> 0.012)
    _DDPM_AB = torch.cumprod(1 - torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2, 0)

    def ddpm_timestep(self, t):
        """The DDPM timestep whose signal ratio matches this step's, so that a guidance window published
        in DDPM timesteps selects the same noise levels here."""
        return int((self._DDPM_AB - float(self.alpha_bar(t))).abs().argmin())

    def add_noise(self, x0hat, noise, t):
        """The interpolant at this step around x0hat, the flow counterpart of scheduler.add_noise."""
        s = self.sigma_at(t)
        return (1 - s) * x0hat + s * noise

    #: the repellency baselines re-noise differently on a flow sampler; see `renoise_next`
    FLOW_RENOISE = True

    def renoise_next(self, x0hat, eps, noise, t):
        """Re-noising of the repellency baselines on this sampler, following their released SD v3 code.

        The state lands on the next sigma rather than the current one, so this takes the step and no
        solver step follows, and the noise it lands with keeps a share of the predicted endpoint eps.
        Replacing that share with fresh noise instead, as the DDPM path does, discards the trajectory
        at every step of the window and destroys the sample on a deterministic solver.
        """
        i = self._idx(t)
        s = float(self.sigmas[i + 1]) if i + 1 < len(self.sigmas) else 0.0
        mixed = s ** 0.5 * eps + (1 - s) ** 0.5 * noise
        return ((1 - s) * x0hat + s * mixed).to(noise.dtype)

    # ═════════════════════════ output ═════════════════════════
    @torch.no_grad()
    def decode(self, x1):
        z = x1.detach().to(self.vae.dtype) / self.scaling_factor + self.shift_factor
        img = self.vae.decode(z).sample
        return self.pipe.image_processor.postprocess(img.detach().float(), output_type="pil")
