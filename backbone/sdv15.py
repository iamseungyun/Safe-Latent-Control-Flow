"""Stable Diffusion v1.4 with DDPM ancestral sampling.

    DDPMScheduler | fp16 weights, float32 compute | 50 steps | guidance 7.5 | 512x512

`revision` selects the published weight snapshot independently of the compute dtype; the fp16 and
main snapshots give different images. base_step reproduces DDPMScheduler.step exactly
(variance_type "fixed_small").
"""

import numpy as np
import torch

from .base import BACKBONES, BaseBackbone, Cond, State


@BACKBONES.register("sdv15")
class SDv15Backbone(BaseBackbone):
    HAS_PAIR = True

    def __init__(self, model_id="CompVis/stable-diffusion-v1-4", steps=50, guidance=7.5,
                 size=512, device="cuda", dtype="fp32", revision="fp16"):
        from diffusers import DDPMScheduler, StableDiffusionPipeline

        self.dev = device
        self.steps, self.guidance, self.size = int(steps), float(guidance), int(size)
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        self.revision = revision

        self.sched = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
        cfg = self.sched.config
        assert cfg.prediction_type == "epsilon", \
            f"base_step assumes epsilon prediction, got {cfg.prediction_type}"
        assert not cfg.clip_sample and not getattr(cfg, "thresholding", False), \
            "base_step reimplements the step in closed form; sample clipping/thresholding is not modelled"
        assert cfg.variance_type == "fixed_small", f"sigma assumes fixed_small, got {cfg.variance_type}"

        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id, scheduler=self.sched, torch_dtype=self.dtype, revision=revision,
            safety_checker=None, requires_safety_checker=False).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.unet.eval()
        self.vae = self.pipe.vae
        self.scaling_factor = self.vae.config.scaling_factor

        self.sched.set_timesteps(self.steps, device=device)
        self.timesteps = self.sched.timesteps                  # descending
        self.ts = np.linspace(0.0, 1.0, self.steps + 1)        # control time, 0 = noise
        # PARITY: keep on CPU, where DDPMScheduler keeps it. A 0-dim CPU tensor times a CUDA tensor
        # takes the scalar kernel; a 0-dim CUDA tensor takes the tensor kernel; they differ by 1 ulp.
        self.ac = self.sched.alphas_cumprod
        self._stride = cfg.num_train_timesteps // self.steps   # DDPM prev_t = t - stride
        self._coef = {}                                        # timestep -> (c0, c1, sigma)
        self._null = self._encode_text("")                     # shared by every prompt

    # ═════════════════════════ conditioning ═════════════════════════
    def _encode_text(self, text, n=1):
        # encode_prompt returns (prompt_embeds, negative_embeds).
        out = self.pipe.encode_prompt(text, self.dev, n, do_classifier_free_guidance=False)
        return out[0] if isinstance(out, tuple) else out       # (n, 77, 768)

    def encode(self, prompt, n=1) -> Cond:
        return Cond(c=self._encode_text(prompt, n), null=self._null.expand(n, -1, -1))

    # ═════════════════════════ deterministic randomness ═════════════════════════
    def init_state(self, seed, n=1, stream=False) -> State:
        """seed    int  -> one generator for the whole (n, ...) block, as the pipeline does.
                list -> one generator per sample, so each sample is reproducible on its own.
        stream  keep the generator live instead of pre-drawing (see State). Not with per-sample seeds.
        """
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

        # PARITY: draw order must match how the pipeline consumes its generator.
        x0 = draw() * self.sched.init_noise_sigma               # latents first ...
        noise = [] if stream else [draw().to(self.dtype) for _ in range(self.steps)]   # ... then per step
        return State(x0=x0.to(self.dtype), noise=noise, ts=self.ts, timesteps=self.timesteps,
                     n=n, seed=seed, gen=g if stream else None)

    # ═════════════════════════ time mapping ═════════════════════════
    def _tt(self, t):
        """control t in [0,1] (0 = noise) -> the model's descending timestep."""
        return self.timesteps[min(int(round(float(t) * self.steps)), self.steps - 1)]

    # ═════════════════════════ denoiser ═════════════════════════
    def eps_branches(self, x_t, conds, t, null=None):
        """Raw per-branch epsilon from one network call on [null, *conds] -> (eps_uncond, [eps_c, ...]).

        `null` overrides the unconditional embedding, i.e. a negative prompt.
        """
        n = x_t.shape[0]
        u = self._null if null is None else null
        emb = torch.cat([u.expand(n, -1, -1)] + list(conds))
        out = self.pipe.unet(torch.cat([x_t] * (len(conds) + 1)), self._tt(t),
                             encoder_hidden_states=emb).sample
        return out[:n], [out[(k + 1) * n:(k + 2) * n] for k in range(len(conds))]

    def _eps(self, x_t, conds, tt):
        """Plain CFG epsilon for each conditioning."""
        n = x_t.shape[0]
        emb = torch.cat([self._null.expand(n, -1, -1)] + list(conds))
        out = self.pipe.unet(torch.cat([x_t] * (len(conds) + 1)), tt, encoder_hidden_states=emb).sample
        eps_u = out[:n]
        return [eps_u + self.guidance * (out[(k + 1) * n:(k + 2) * n] - eps_u) for k in range(len(conds))]

    def _tweedie(self, x_t, eps, tt):
        ab = self.ac[tt]
        # PARITY: exactly DDPMScheduler's pred_original_sample, `** 0.5` and all.
        return (x_t - (1 - ab) ** 0.5 * eps) / ab ** 0.5              # x0hat (differentiable)

    def denoiser(self, x_t, c_emb, t):
        tt = self._tt(t)
        return self._tweedie(x_t, self._eps(x_t, [c_emb], tt)[0], tt)

    def denoiser_pair(self, x_t, c_a, c_b, t):
        tt = self._tt(t)
        ea, eb = self._eps(x_t, [c_a, c_b], tt)
        return self._tweedie(x_t, ea, tt), self._tweedie(x_t, eb, tt)

    # ═════════════════════════ reference dynamics ═════════════════════════
    def alpha_bar(self, t):
        return self.ac[self._tt(t)]

    def step_coeffs(self, t):
        """(c0, c1, sigma) of the DDPM ancestral step, cached per timestep.

        Follows DDPMScheduler.step expression for expression; the evaluation order is kept as written,
        since reassociating it changes the result in the last bit.
        """
        tt = self._tt(t)
        key = int(tt)
        if key not in self._coef:
            prev = key - self._stride
            ab_t = self.ac[key]
            ab_p = self.ac[prev] if prev >= 0 else torch.ones_like(ab_t)
            bp_t, bp_p = 1 - ab_t, 1 - ab_p
            alpha_cur = ab_t / ab_p
            beta_cur = 1 - alpha_cur
            c0 = (ab_p ** 0.5 * beta_cur) / bp_t
            c1 = alpha_cur ** 0.5 * bp_p / bp_t
            var = torch.clamp(bp_p / bp_t * beta_cur, min=1e-20)     # fixed_small
            self._coef[key] = (c0, c1, var ** 0.5)
        return self._coef[key]

    def g2(self, t):
        """g(t)^2 dt of the reference SDE as discretised here: the per-step noise variance sigma(t)^2."""
        return float(self.step_coeffs(t)[2]) ** 2

    def base_step(self, st: State, x_t, x0hat, i, t):
        c0, c1, sigma = self.step_coeffs(t)
        x = c0 * x0hat + c1 * x_t
        # PARITY: diffusers guards the variance term with `if t > 0`, and the last scheduled timestep
        # is 0 in some diffusers versions and 1 in others -- read it rather than assume.
        return x + sigma * st.step_noise(i, x) if int(self._tt(t)) > 0 else x

    # ═════════════════════════ output ═════════════════════════
    @torch.no_grad()
    def decode(self, x1):
        img = self.vae.decode(x1.detach() / self.scaling_factor).sample
        return self.pipe.image_processor.postprocess(img.detach(), output_type="pil")
