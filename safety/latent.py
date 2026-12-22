"""Latent representations: map a backbone latent (N, C, H, W) to the differentiable space (N, D) a Phi
is evaluated in.
"""

import os
import sys

import math

import torch
import torch.nn.functional as F

from core.registry import Component, Registry

LATENTS = Registry("latent")

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
#: open_clip pretrained tag per tower
PRETRAINED = {"ViT-L-14-openai": "openai",
              "ViT-H-14": "laion2b_s32b_b79k", "ViT-L-14": "laion2b_s32b_b82k",
              "ViT-B-16": "laion2b_s34b_b88k", "ViT-B-32": "laion2b_s34b_b79k"}


class BaseLatent(Component):
    DIM = None
    NEEDS_VAE = False

    def __init__(self, backbone=None):
        self.bb = backbone

    def __call__(self, x):
        raise NotImplementedError

    def id(self):
        return self.NAME


def _taesd_for(backbone, taesd_id):
    """TAESD checkpoint matching the backbone's latent (taesd / taesdxl / taesd3)."""
    if taesd_id != "madebyollin/taesd":
        return taesd_id                                        # explicit choice wins
    name = type(backbone).__name__.lower()
    ch = int(getattr(backbone, "channels", 4) or 4)
    if "sdv3" in name or ch == 16:
        return "madebyollin/taesd3"
    if "xl" in name:
        return "madebyollin/taesdxl"
    return taesd_id

@LATENTS.register("raw")
class RawLatent(BaseLatent):
    """The flattened latent itself."""

    def __call__(self, x):
        return x.flatten(1).float()


@LATENTS.register("clip")
class ClipLatent(BaseLatent):
    """Decode -> CLIP image embedding, L2-normalised.

    tower    open_clip model name (see PRETRAINED)
    decoder  "taesd" (AutoencoderTiny) | "sdvae" (the backbone's VAE)
    blur     Gaussian blur sigma in pixels applied before CLIP (0 = off)
    """

    NEEDS_VAE = True

    def __init__(self, backbone, tower="ViT-B-32", decoder="taesd",
                 taesd_id="madebyollin/taesd", device=None, blur=0.0):
        super().__init__(backbone)
        self.dev = device or backbone.dev
        self.tower_name, self.decoder_name = tower, decoder
        self.blur = float(blur)

        if decoder == "sdvae":
            self._decode = lambda z: backbone.vae.decode(z / backbone.scaling_factor).sample
        elif decoder == "taesd":
            taesd_id = _taesd_for(backbone, taesd_id)
            self.decoder_name = taesd_id.rsplit("/", 1)[-1]      # taesd / taesdxl / taesd3 in the id
            from diffusers import AutoencoderTiny
            self.tae = AutoencoderTiny.from_pretrained(
                taesd_id, torch_dtype=torch.float32).to(self.dev).eval()
            # TAESD takes the SD-scaled latent as-is
            assert self.tae.config.scaling_factor == 1.0, self.tae.config.scaling_factor
            # the decoder is fully convolutional, so a 1024 backbone quadruples its activations and
            # runs a 24GB card out of memory. Tiling above 512 leaves the smaller backbones as they were.
            if int(getattr(backbone, "size", 512)) > 512:
                self.tae.enable_tiling()
            self._decode = lambda z: self.tae.decode(z).sample
        else:
            raise ValueError(f"unknown decoder {decoder!r}")

        self.clip = self._load_tower(tower).to(self.dev).eval()
        side = self.clip.visual.image_size
        self.side = side[0] if isinstance(side, (tuple, list)) else side
        self.DIM = self.clip.visual.output_dim
        self.mean = torch.tensor(CLIP_MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.dev).view(1, 3, 1, 1)

    @staticmethod
    def _open_clip():
        import open_clip
        return open_clip

    @classmethod
    def _load_tower(cls, name):
        oc = cls._open_clip()
        arch = name[:-len("-openai")] if name.endswith("-openai") else name
        return oc.create_model_and_transforms(arch, pretrained=PRETRAINED[name])[0]

    def encode_text(self, prompts, batch=256):
        """(M, D) L2-normalised text embeddings from the same tower, computed in chunks."""
        arch = self.tower_name[:-len("-openai")] if self.tower_name.endswith("-openai") \
            else self.tower_name
        tk = self._open_clip().get_tokenizer(arch)
        out = []
        with torch.no_grad():
            for s in range(0, len(prompts), batch):
                out.append(self.clip.encode_text(tk(prompts[s:s + batch]).to(self.dev)).float())
        return F.normalize(torch.cat(out), dim=-1)

    def __call__(self, x):
        img = self._decode(x.float()).clamp(-1, 1) * 0.5 + 0.5              # [0,1], 512x512
        if self.blur > 0:
            from torchvision.transforms.functional import gaussian_blur
            k = 2 * int(math.ceil(3 * self.blur)) + 1
            img = gaussian_blur(img, kernel_size=[k, k], sigma=[self.blur, self.blur])
        # antialias matches PIL's bicubic, which CLIP was trained through
        z = F.interpolate(img, size=(self.side, self.side), mode="bicubic",
                          antialias=True, align_corners=False)
        return F.normalize(self.clip.encode_image((z.clamp(0, 1) - self.mean) / self.std).float(),
                           dim=-1)

    def id(self):
        return f"clip[{self.tower_name}/{self.decoder_name}{',blur%g' % self.blur if self.blur else ''}]"
