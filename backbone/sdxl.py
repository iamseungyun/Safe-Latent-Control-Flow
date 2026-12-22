"""SDXL base with DDPM ancestral sampling over SDXL's own noise schedule.

Differences from sdv15: two text encoders, giving a 2048-d sequence embedding plus a 1280-d pooled
embedding and size/crop time_ids (carried in Cond.extra); 128x128 latents at 1024x1024; and the
fp16-fix VAE by default when running in fp16. step_coeffs, g2 and base_step are the same closed
forms as sdv15.
"""

import numpy as np
import torch

from .base import BACKBONES, BaseBackbone, Cond, State


@BACKBONES.register("sdxl")
class SDXLBackbone(BaseBackbone):
    HAS_PAIR = True

    def __init__(self, model_id="stabilityai/stable-diffusion-xl-base-1.0", steps=50, guidance=7.5,
                 size=1024, device="cuda", dtype="fp16", vae_id=None, variant="fp16"):
        from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline

        self.dev = device
        self.steps, self.guidance, self.size = int(steps), float(guidance), int(size)
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]

        # SDXL ships an Euler scheduler; the reference process this tree controls is the DDPM
        # ancestral one, read off the same betas.
        self.sched = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler",
                                                   variance_type="fixed_small", clip_sample=False,
                                                   thresholding=False, prediction_type="epsilon")
        cfg = self.sched.config
        assert cfg.prediction_type == "epsilon", cfg.prediction_type
        assert cfg.variance_type == "fixed_small", cfg.variance_type

        kw = {}
        if self.dtype is torch.float16:
            vae_id = vae_id or "madebyollin/sdxl-vae-fp16-fix"
        if vae_id:
            kw["vae"] = AutoencoderKL.from_pretrained(vae_id, torch_dtype=self.dtype)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id, scheduler=self.sched, torch_dtype=self.dtype,
            variant=variant if self.dtype is torch.float16 else None,
            use_safetensors=True, add_watermarker=False, **kw).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.unet.eval()
        self.vae = self.pipe.vae
        # decoding 128x128 latents to 1024 px peaks high in one conv; slicing splits the batch and
        # tiling splits the image plane.
        self.vae.enable_slicing(); self.vae.enable_tiling()
        self.scaling_factor = self.vae.config.scaling_factor

        self.sched.set_timesteps(self.steps, device=device)
        self.timesteps = self.sched.timesteps
        self.ts = np.linspace(0.0, 1.0, self.steps + 1)
        self.ac = self.sched.alphas_cumprod
        self._stride = cfg.num_train_timesteps // self.steps
        self._coef = {}
        self._pool = {}                      # data_ptr(embedding) -> pooled vector, set by encode()
        self._null, self._null_pool = self._encode_text("")
        self._time_ids = self._make_time_ids()

    # ═════════════════════════ conditioning ═════════════════════════
    def _encode_text(self, text, n=1):
        pe, _, pooled, _ = self.pipe.encode_prompt(prompt=text, device=self.dev,
                                                   num_images_per_prompt=n,
                                                   do_classifier_free_guidance=False)
        self._pool[pe.data_ptr()] = pooled
        return pe, pooled

    def _make_time_ids(self):
        s = (self.size, self.size)
        ids = self.pipe._get_add_time_ids(
            s, (0, 0), s, dtype=self.dtype,
            text_encoder_projection_dim=self.pipe.text_encoder_2.config.projection_dim)
        return ids.to(self.dev)

    def encode(self, prompt, n=1) -> Cond:
        c, pooled = self._encode_text(prompt, n)
        null = self._null.expand(n, -1, -1)
        self._pool[null.data_ptr()] = self._null_pool.expand(n, -1)
        return Cond(c=c, null=null, extra={"pooled": pooled, "null_pooled": self._null_pool})

    def _pooled_of(self, emb):
        p = self._pool.get(emb.data_ptr())
        if p is None:                                   # a control moved the embedding: keep its pool
            p = self._null_pool
        n = emb.shape[0]                                # a rollout batches M completions of one prompt,
        if p.shape[0] == n:                             # so the cached pool can be narrower than emb
            return p
        return p[:1].expand(n, -1)

    def _added(self, embs):
        pooled = torch.cat([self._pooled_of(e) for e in embs])
        return {"text_embeds": pooled.to(self.dtype),
                "time_ids": self._time_ids.expand(pooled.shape[0], -1).to(self.dtype)}

    # ═════════════════════════ deterministic randomness ═════════════════════════
    def init_state(self, seed, n=1, stream=False) -> State:
        side = self.size // 8
        shape = (n, 4, side, side)
        gen = lambda s: torch.Generator(device=self.dev).manual_seed(int(s))
        if isinstance(seed, (list, tuple)):
            assert not stream and len(seed) == n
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

    # ═════════════════════════ time mapping / denoiser ═════════════════════════
    def _tt(self, t):
        return self.timesteps[min(int(round(float(t) * self.steps)), self.steps - 1)]

    def eps_branches(self, x_t, conds, t, null=None):
        n = x_t.shape[0]
        u = self._null if null is None else null
        u = u.expand(n, -1, -1)
        embs = [u] + [c for c in conds]
        out = self.pipe.unet(torch.cat([x_t] * len(embs)), self._tt(t),
                             encoder_hidden_states=torch.cat(embs),
                             added_cond_kwargs=self._added(embs)).sample
        return out[:n], [out[(k + 1) * n:(k + 2) * n] for k in range(len(conds))]

    def _eps(self, x_t, conds, tt):
        n = x_t.shape[0]
        embs = [self._null.expand(n, -1, -1)] + [c for c in conds]
        out = self.pipe.unet(torch.cat([x_t] * len(embs)), tt,
                             encoder_hidden_states=torch.cat(embs),
                             added_cond_kwargs=self._added(embs)).sample
        eps_u = out[:n]
        return [eps_u + self.guidance * (out[(k + 1) * n:(k + 2) * n] - eps_u)
                for k in range(len(conds))]

    def _tweedie(self, x_t, eps, tt):
        ab = self.ac[tt].to(x_t.device)
        return (x_t - (1 - ab) ** 0.5 * eps) / ab ** 0.5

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
            var = torch.clamp(bp_p / bp_t * beta_cur, min=1e-20)
            self._coef[key] = (c0, c1, var ** 0.5)
        return self._coef[key]

    def g2(self, t):
        return float(self.step_coeffs(t)[2]) ** 2

    def base_step(self, st: State, x_t, x0hat, i, t):
        c0, c1, sigma = self.step_coeffs(t)
        c0, c1, sigma = (v.to(x_t.device) if torch.is_tensor(v) else v for v in (c0, c1, sigma))
        x = c0 * x0hat + c1 * x_t
        return x + sigma * st.step_noise(i, x) if int(self._tt(t)) > 0 else x

    # ═════════════════════════ output ═════════════════════════
    @torch.no_grad()
    def decode(self, x1):
        img = self.vae.decode(x1.detach().to(self.vae.dtype) / self.scaling_factor).sample
        return self.pipe.image_processor.postprocess(img.detach().float(), output_type="pil")
