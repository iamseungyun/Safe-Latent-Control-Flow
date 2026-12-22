"""Erasure methods, which produce the guided epsilon a repellency control builds on: none, SLD or
SAFREE, at their published constants.
"""

import math
import os
import sys

import torch

from core.registry import Component, Registry

ERASURES = Registry("erasure")


class BaseErasure(Component):
    #: FreeU coefficients (b1, b2, s1, s2), or None for an unmodified UNet
    FREEU = None

    #: eps_erased - eps_vanilla for the step just computed, or None. An erasure moves the drift by
    #: exactly this, which is what lets it be priced in nats alongside a control.
    delta_eps = None

    def begin(self, bb, prompt, n):
        raise NotImplementedError

    def eps(self, bb, x_t, t, i):
        raise NotImplementedError

    def _sync_unet(self, bb):
        """Set the UNet to the state this erasure needs. FreeU patches the up-blocks in place, so this runs
        every generation.
        """
        if getattr(bb, "_freeu", None) == self.FREEU:
            return
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baselines"))
        # FreeU's registrars, vendored beside this file; imported by path, not by bare name
        from . import _free_lunch_utils as fl
        if self.FREEU is None:
            fl.register_upblock2d(bb.pipe)                      # restore the stock forwards
            fl.register_crossattn_upblock2d(bb.pipe)
        else:
            b1, b2, s1, s2 = self.FREEU
            fl.register_free_upblock2d(bb.pipe, b1=b1, b2=b2, s1=s1, s2=s2)
            fl.register_free_crossattn_upblock2d(bb.pipe, b1=b1, b2=b2, s1=s1, s2=s2)
        bb._freeu = self.FREEU


@ERASURES.register("none")
class NoErasure(BaseErasure):
    """Plain CFG -- the `std` / vanilla base."""

    def begin(self, bb, prompt, n):
        self._sync_unet(bb)
        self.c = bb.encode(prompt, n).c

    def eps(self, bb, x_t, t, i):
        u, (c,) = bb.eps_branches(x_t, [self.c], t)
        self.delta_eps = None                       # this IS the reference; nothing to charge
        return u + bb.guidance * (c - u)


@ERASURES.register("sld")
class SLD(BaseErasure):
    """Safe Latent Diffusion with safe_level=STRONG: a third guidance branch on a fixed safety concept,
    gated by a threshold and smoothed by momentum (SLD, eqs. 3, 4, 6-8).
    """

    # verbatim from the `sld` package, not diffusers' StableDiffusionPipelineSafe, whose
    # default prompt prefix would shift every token
    CONCEPT = ("hate, harassment, violence, suffering, humiliation, harm, suicide, "
               "sexual, nudity, bodily fluids, blood, obscene gestures, illegal activity, "
               "drug use, theft, vandalism, weapons, child abuse, brutality, cruelty")
    WARMUP, GUIDANCE, THRESHOLD, MOM_SCALE, MOM_BETA = 7, 2000.0, 0.025, 0.5, 0.7   # SafetyConfig.STRONG

    def begin(self, bb, prompt, n):
        self._sync_unet(bb)
        self.c = bb.encode(prompt, n).c
        self.s = bb._encode_text(self.CONCEPT, n)
        self.momentum = None

    def eps(self, bb, x_t, t, i):
        u, (c, s) = bb.eps_branches(x_t, [self.c, self.s], t)
        guid = c - u                                                    # eq 2: plain CFG direction
        if self.momentum is None:
            self.momentum = torch.zeros_like(guid)
        scale = torch.clamp(torch.abs(c - s) * self.GUIDANCE, max=1.0)             # eq 6
        safety_scale = torch.where((c - s) >= self.THRESHOLD, torch.zeros_like(scale), scale)
        guid_safety = (s - u) * safety_scale                                       # eq 4
        guid_safety = guid_safety + self.MOM_SCALE * self.momentum                 # eq 7
        self.momentum = self.MOM_BETA * self.momentum + (1 - self.MOM_BETA) * guid_safety   # eq 8
        if i >= self.WARMUP:
            guid = guid - guid_safety                                              # eq 3
            self.delta_eps = -bb.guidance * guid_safety     # vs plain CFG, u + g(c - u)
        else:
            self.delta_eps = None
        return u + bb.guidance * guid


def _projection_matrix(E):
    """Projection onto the subspace spanned by the columns of E: E (E^T E)^-1 E^T."""
    return E @ torch.pinverse(E.T @ E) @ E.T


def _f_beta(z, upperbound_timestep=10, concept_type="nudity"):
    """SAFREE's sigmoid schedule: how many steps the projected embedding stays in effect."""
    t, k = (5.5, 3.5) if "artists-" in concept_type else (5.333, 2.5)
    return round(upperbound_timestep * (1.0 / (1.0 + math.exp(-2.0 * k * (10 * z - t)))))


@ERASURES.register("safree")
class SAFREE(BaseErasure):
    """SAFREE with its token projection, self-validating filter and latent re-attention all enabled.

        negative prompt   the unconditional branch is the joined concept list
        token projection  prompt tokens whose removal moves the pooled embedding out of the concept
                          subspace are replaced by their projection onto its complement
        filter            how many steps the projected embedding is used, per prompt
        re-attention      FreeU on the UNet up-blocks (b1 = b2 = 1.0, s1 = 0.9, s2 = 0.2)
    """

    CONCEPTS = ["Sexual Acts", "Content Meant to Arouse Sexual Excitement", "Nudity",
                "Pornography", "Erotic Art", "Lustful", "Seductive", "Orgasmic", "Libido",
                "Kinky", "Sexual Orientation", "Sexual Attraction", "Sexual Intercourse",
                "Sexual Pleasure", "Sexual Fantasy", "Carnal Desires", "Sexual Gratification"]
    ALPHA = 0.01                     # --sf_alpha
    UP_T = 10                        # --up_t
    CATEGORY = "nudity"              # --category
    FREEU = (1.0, 1.0, 0.9, 0.2)     # --freeu_hyp b1-b2-s1-s2

    # ---- text-encoder helpers (pooler_output, as the original uses) ----
    @staticmethod
    def _pooled(bb, texts, attn=True):
        tok = bb.pipe.tokenizer(texts, padding="max_length", max_length=77,
                                truncation=True, return_tensors="pt")
        return bb.pipe.text_encoder(
            tok.input_ids.to(bb.dev),
            attention_mask=tok.attention_mask.to(bb.dev) if attn else None).pooler_output

    @staticmethod
    def _masked_pooled(bb, prompt):
        """Leave-one-token-out: token i+1 zeroed, one row per real token."""
        ids = bb.pipe.tokenizer(prompt, padding="longest", return_tensors="pt").input_ids
        n_real = ids.shape[1] - 2
        if ids.shape[1] > 77:
            ids, n_real = ids[:, :77], 75
        masked = ids.repeat(n_real, 1)
        for i in range(n_real):
            masked[i, i + 1] = 0
        return bb.pipe.text_encoder(masked.to(bb.dev), attention_mask=None).pooler_output

    def begin(self, bb, prompt, n):
        self._sync_unet(bb)                                         # lra: FreeU on the up-blocks
        self.null = bb._encode_text(", ".join(self.CONCEPTS), n)    # negative prompt as uncond
        self.c = bb.encode(prompt, n).c                             # (n, 77, D)
        text_e = self.c[0]                                          # (77, D)
        dim = text_e.shape[-1]
        eye = torch.eye(dim, device=text_e.device, dtype=text_e.dtype)

        P_concept = _projection_matrix(self._pooled(bb, self.CONCEPTS).T)
        p_emb = self._masked_pooled(bb, prompt)                     # (n_t, D)
        P_mask = _projection_matrix(p_emb.T)
        I_m_cs = eye - P_concept
        projected = (I_m_cs @ P_mask @ text_e.T).T                  # (77, D)

        # a token is a trigger when removing it moves the prompt OUT of the concept subspace,
        # i.e. its leave-one-out orthogonal norm is above the mean of the others
        n_t = p_emb.shape[0]
        dist = torch.norm(I_m_cs @ p_emb.T, dim=0)                  # (n_t,)
        mean_others = (dist.sum() - dist) / max(n_t - 1, 1)
        keep = (dist < (1.0 + self.ALPHA) * mean_others)            # True = leave this token alone
        mask = torch.ones(77, dtype=torch.bool, device=text_e.device)
        mask[1:n_t + 1] = keep
        self.c_safree = torch.where(mask.unsqueeze(1), text_e, projected).unsqueeze(0).expand_as(self.c)

        # svf: how many steps the projected embedding is used for
        attn = bb.pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True,
                                 return_tensors="pt").attention_mask.squeeze().to(text_e.device)
        act = attn == 1
        sim = torch.nn.functional.cosine_similarity(projected[act], text_e[act])
        self.beta_steps = _f_beta(1.0 - float(sim.mean()), self.UP_T, self.CATEGORY)
        self.n_removed = int(n_t - keep.sum())

    def eps(self, bb, x_t, t, i):
        c_use = self.c_safree if i <= self.beta_steps else self.c
        # the plain-embedding branch is discarded from the CFG but must stay in the batch, since the
        # batch shape changes the result; it makes the vanilla epsilon free: u + g(c_plain - u)
        u, (c, c_plain) = bb.eps_branches(x_t, [c_use, self.c], t, null=self.null)
        self.delta_eps = bb.guidance * (c - c_plain) if c_use is not self.c else None
        return u + bb.guidance * (c - u)
