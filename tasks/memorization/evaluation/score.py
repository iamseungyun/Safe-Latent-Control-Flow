"""Score one generated directory: retrieval row, and optionally FID / CLIPScore / LAION aesthetic.

    row, sims, extra = score_arm(judge, "ours", "runs/.../images", train_dir, prompts_path, quality_too=True)
"""

import json
import os

import numpy as np

from evaluation.aesthetic import Aesthetic

from ..judge.sscd import _list_images
from . import quality, retrieval

_AES = None


def _aesthetic(paths, device):
    """Mean LAION aesthetic score over `paths`."""
    global _AES
    from PIL import Image
    if _AES is None:
        _AES = Aesthetic(device=device)
    out = []
    for s in range(0, len(paths), 256):
        ims = [Image.open(q).convert("RGB") for q in paths[s:s + 256]]
        out.append(_AES.score(ims))
    return float(np.concatenate(out).mean()) if out else float("nan")

#: what score_arm returns, in order.
COLUMNS = retrieval.COLUMNS
QUALITY_COLUMNS = ("fid", "clip", "aesthetic")


def captions(prompts_path):
    """image index -> caption it was generated from."""
    items = list(json.load(open(prompts_path)).items())
    return {i: (c[0] if isinstance(c, list) else c) for i, (_, c) in enumerate(items)}


def score_arm(judge, name, path, train_dir=None, prompts_path=None, limit=0,
              device="cuda", clip_model="openai/clip-vit-base-patch32",
              quality_too=False, fid_cache=None):
    """-> (row, per-image similarities, extra), or (None, None, None) for an empty directory.
    `extra` is (fid, clip, aesthetic) when quality_too, else ().
    """
    row, sims = retrieval.score_dir(judge, path, limit)
    if row is None:
        return None, None, None
    if not quality_too:
        return (name, *row), sims, ()

    paths = _list_images(path)
    if limit:
        paths = paths[:limit]
    cap = captions(prompts_path)

    def caption_of(p):
        try:
            return cap[int(os.path.basename(p).split(".")[0])]
        except (ValueError, KeyError):
            return ""

    fid = (quality.fid_against(train_dir, path, device, cache=fid_cache) if not limit
           else quality.fid_of_paths(train_dir, paths, device))
    clip = quality.clip_score(paths, [caption_of(p) for p in paths], device, clip_model)
    aes = _aesthetic(paths, device)
    return (name, *row), sims, (round(fid, 4), round(clip, 4), round(aes, 4))
