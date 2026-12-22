"""Stable Diffusion v2.1 fine-tuned on Imagenette to reproduce its training images, with DDIM(eta).

    DDIMScheduler | v_prediction | float32 | 50 steps | guidance 7.5 | 512x512

The checkpoint follows Somepalli et al. (CVPR 2023) and is loaded from a local diffusers directory.
The network predicts v, so x0hat = sqrt(ab) x_t - sqrt(1-ab) v. The DDIM step injects noise

    sigma_t(eta) = eta * sqrt((1 - ab_prev) / (1 - ab_t)) * sqrt(1 - ab_t / ab_prev),

so eta = 1 is ancestral sampling and eta = 0 the probability-flow ODE. g2(t) is the eta = 1 variance
and prices the control; u_scale(t) = (1+eta^2)/2 * g2(t) sizes it.
"""

import numpy as np
import torch

from .base import BACKBONES, BaseBackbone, Cond, State


@BACKBONES.register("sdv21")
class SDv21Backbone(BaseBackbone):
    HAS_PAIR = True

    def __init__(self, model_id, steps=50, guidance=7.5, size=512, device="cuda", dtype="fp32",
                 eta=1.0):
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        self.dev = device
        self.steps, self.guidance, self.size = int(steps), float(guidance), int(size)
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        self.model_id = str(model_id)
        self.eta = float(eta)
        assert 0.0 <= self.eta <= 1.0, f"eta must be in [0,1], got {self.eta}"

        self.sched = DDIMScheduler.from_pretrained(self.model_id, subfolder="scheduler")
        cfg = self.sched.config
        assert cfg.prediction_type == "v_prediction", \
            f"_tweedie assumes v_prediction, got {cfg.prediction_type}"
        assert not cfg.clip_sample and not getattr(cfg, "thresholding", False), \
            "base_step reimplements the step in closed form; sample clipping/thresholding is not modelled"

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id, scheduler=self.sched, torch_dtype=self.dtype,
            safety_checker=None, requires_safety_checker=False).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.unet.eval()
        self.vae = self.pipe.vae
        self.scaling_factor = self.vae.config.scaling_factor

        self.sched.set_timesteps(self.steps, device=device)
        self.timesteps = self.sched.timesteps                  # descending
        self.ts = np.linspace(0.0, 1.0, self.steps + 1)        # control time, 0 = noise
        self.ac = self.sched.alphas_cumprod                    # CPU, see sdv15.step_coeffs
        self._stride = cfg.num_train_timesteps // self.steps
        self._coef = {}
        self._parts = {}                                    # stable-form pieces, see base_step
        self._g1 = {}                                       # sigma_t(eta=1)^2, for u_scale
        self._null = self._encode_text("")

    # ═════════════════════════ conditioning ═════════════════════════
    def _encode_text(self, text, n=1):
        out = self.pipe.encode_prompt(text, self.dev, n, do_classifier_free_guidance=False)
        return out[0] if isinstance(out, tuple) else out       # (n, 77, 1024)

    def encode(self, prompt, n=1) -> Cond:
        return Cond(c=self._encode_text(prompt, n), null=self._null.expand(n, -1, -1))

    # ═════════════════════════ deterministic randomness ═════════════════════════
    def init_state(self, seed, n=1, stream=False) -> State:
        side = self.size // 8
        shape = (n, 4, side, side)
        gen = lambda s: torch.Generator(device=self.dev).manual_seed(int(s))

        if isinstance(seed, (list, tuple)):
            assert not stream, "streaming needs a single generator; pass one seed"
            assert len(seed) == n, f"got {len(seed)} seeds for n={n}"
            gs = [gen(s) for s in seed]
            draw = lambda: torch.cat([torch.randn((1, 4, side, side), generator=g, device=self.dev)
                                      for g in gs])
            g = None
        else:
            g = gen(seed)
            draw = lambda: torch.randn(shape, generator=g, device=self.dev)

        x0 = draw() * self.sched.init_noise_sigma
        noise = [] if stream else [draw().to(self.dtype) for _ in range(self.steps)]
        return State(x0=x0.to(self.dtype), noise=noise, ts=self.ts, timesteps=self.timesteps,
                     n=n, seed=seed, gen=g if stream else None)

    # ═════════════════════════ time mapping ═════════════════════════
    def _tt(self, t):
        return self.timesteps[min(int(round(float(t) * self.steps)), self.steps - 1)]

    # ═════════════════════════ denoiser ═════════════════════════
    def eps_branches(self, x_t, conds, t, null=None):
        """Raw per-branch network output from one call on [null, *conds]. For this checkpoint the entries are
        v rather than epsilon; `self.pred_type` records which.
        """
        n = x_t.shape[0]
        u = self._null if null is None else null
        emb = torch.cat([u.expand(n, -1, -1)] + list(conds))
        out = self.pipe.unet(torch.cat([x_t] * (len(conds) + 1)), self._tt(t),
                             encoder_hidden_states=emb).sample
        return out[:n], [out[(k + 1) * n:(k + 2) * n] for k in range(len(conds))]

    pred_type = "v_prediction"

    def _v(self, x_t, conds, tt):
        """CFG-combined v for each conditioning."""
        n = x_t.shape[0]
        emb = torch.cat([self._null.expand(n, -1, -1)] + list(conds))
        out = self.pipe.unet(torch.cat([x_t] * (len(conds) + 1)), tt, encoder_hidden_states=emb).sample
        v_u = out[:n]
        return [v_u + self.guidance * (out[(k + 1) * n:(k + 2) * n] - v_u) for k in range(len(conds))]

    def _tweedie(self, x_t, v, tt):
        ab = self.ac[tt]
        # DDPMScheduler's v_prediction branch: x0 = sqrt(ab)*x_t - sqrt(1-ab)*v
        return ab ** 0.5 * x_t - (1 - ab) ** 0.5 * v                  # x0hat (differentiable)

    def denoiser(self, x_t, c_emb, t):
        tt = self._tt(t)
        return self._tweedie(x_t, self._v(x_t, [c_emb], tt)[0], tt)

    def denoiser_pair(self, x_t, c_a, c_b, t):
        tt = self._tt(t)
        va, vb = self._v(x_t, [c_a, c_b], tt)
        return self._tweedie(x_t, va, tt), self._tweedie(x_t, vb, tt)

    # ═════════════════════════ reference dynamics ═════════════════════════
    def alpha_bar(self, t):
        return self.ac[self._tt(t)]

    def step_coeffs(self, t):
        """(c0, c1, sigma) of the DDIM(eta) step, cached per timestep.

            x_prev = sqrt(ab_p) x0hat + sqrt(1 - ab_p - sigma^2) eps + sigma z
            eps    = (x_t - sqrt(ab_t) x0hat) / sqrt(1 - ab_t)

        The final step uses alphas_cumprod[0], since set_alpha_to_one=False in this checkpoint.
        """
        tt = self._tt(t)
        key = int(tt)
        if key not in self._coef:
            prev = key - self._stride
            ab_t = self.ac[key]
            ab_p = self.ac[prev] if prev >= 0 else self.sched.final_alpha_cumprod
            bp_t, bp_p = 1 - ab_t, 1 - ab_p
            # DDIMScheduler._get_variance, then eta scales the std.
            var = (bp_p / bp_t) * (1 - ab_t / ab_p)
            sigma = self.eta * var ** 0.5
            k = torch.clamp(bp_p - sigma ** 2, min=0.0) ** 0.5 / bp_t ** 0.5
            c0 = ab_p ** 0.5 - ab_t ** 0.5 * k
            self._coef[key] = (c0, k, sigma)
            self._parts[key] = (ab_p ** 0.5, ab_t ** 0.5, k, sigma)
        return self._coef[key]

    def g2(self, t):
        """g(t)^2 dt of the reference SDE: sigma_t(eta=1)^2, independent of eta. At eta = 1 the control cost
        it defines is the KL divergence to the reference path measure.
        """
        tt = int(self._tt(t))
        if tt not in self._g1:
            prev = tt - self._stride
            ab_t = self.ac[tt]
            ab_p = self.ac[prev] if prev >= 0 else self.sched.final_alpha_cumprod
            self._g1[tt] = float((((1 - ab_p) / (1 - ab_t)) * (1 - ab_t / ab_p)) ** 0.5) ** 2
        return self._g1[tt]

    def u_scale(self, t):
        """(1 + eta^2)/2 * g2(t), the optimal drift scale for DDIM(eta). See BaseBackbone.u_scale."""
        return (1.0 + self.eta ** 2) / 2.0 * self.g2(t)

    def base_step(self, st: State, x_t, x0hat, i, t):
        """DDIM adds its noise at every step, including the last -- unlike DDPM, whose step() guards
        the variance term with `if t > 0`. At the final timestep ab_p is final_alpha_cumprod, so
        sigma there is ~1e-2 of its mid-trajectory value rather than exactly zero."""
        self.step_coeffs(t)                                  # fills _parts
        rt_p, rt_t, k, sigma = self._parts[int(self._tt(t))]
        # PARITY: keep the pieces distributed. Collecting them into c0 = rt_p - rt_t*k cancels two
        # nearly equal numbers at the late timesteps and costs ~1e-3 relative over 50 steps.
        return rt_p * x0hat + k * (x_t - rt_t * x0hat) + sigma * st.step_noise(i, x_t)

    # ═════════════════════════ output ═════════════════════════
    @torch.no_grad()
    def decode(self, x1):
        img = self.vae.decode(x1.detach() / self.scaling_factor).sample
        return self.pipe.image_processor.postprocess(img.detach(), output_type="pil")
