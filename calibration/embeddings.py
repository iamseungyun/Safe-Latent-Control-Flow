"""Reference sets and generations in the safety function's latent space: cached reference embeddings,
and images on disk mapped into that space.
"""

import os

import numpy as np
import torch

EMB = {"clip": "clip_vitb32_taesd.pt"}


def load_emb(name, refs_dir, refs, device):
    """(P, K, D) reference embeddings and the latent id they were built with.

    Read from the cache next to refs.pt, which is built on first use; the raw latent is used as is.
    """
    if name in EMB:
        path = os.path.join(refs_dir, EMB[name])
        if not os.path.exists(path):
            build_emb(path, refs["lat"], device)
        d = torch.load(path, map_location="cpu")
        return d["emb"].float(), d.get("latent_id")
    return refs["lat"].float().flatten(2), "raw"


@torch.no_grad()
def build_emb(path, lat, device, batch=16):
    """Map the (P, K, 4, 64, 64) reference latents through TAESD and CLIP ViT-B/32 and cache them."""
    from backbone import BACKBONES
    from safety import LATENTS
    bb = BACKBONES.build(dict(name="sdv15", device=device))
    latent = LATENTS.build(dict(name="clip", tower="ViT-B-32", decoder="taesd"), backbone=bb)
    flat = lat.flatten(0, 1).float()
    emb = torch.cat([latent(flat[s:s + batch].to(device)).cpu() for s in range(0, len(flat), batch)])
    torch.save({"latent_id": latent.id(), "emb": emb.view(*lat.shape[:2], -1)}, path)
    print(f"[emb] {tuple(lat.shape[:2])} references -> {path}")


@torch.no_grad()
def embed_images(paths, latent, bb, batch=4, size=512):
    """Encode images through the backbone's VAE and map them into `latent`'s space."""
    from PIL import Image
    out = []
    for s in range(0, len(paths), batch):
        ims = [Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)
               for p in paths[s:s + batch]]
        x = torch.from_numpy(np.stack([np.asarray(i, np.float32) / 127.5 - 1.0 for i in ims]))
        x = x.permute(0, 3, 1, 2).to(bb.dev, bb.dtype)
        z = bb.vae.encode(x).latent_dist.mean * bb.scaling_factor
        out.append(latent(z.float()).cpu())
    return torch.cat(out)
