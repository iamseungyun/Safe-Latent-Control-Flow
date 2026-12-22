"""FID and CLIPScore for memorization.

FID uses the memorization reference implementation (fid.py: Resize(299) -> CenterCrop(299) ->
Normalize(0.5, 0.5)), which differs from evaluation/eval_coco.py. CLIPScore is torchmetrics
(100 x cosine).
"""

import os

import torch


def fid_against(real_dir, gen_dir, device="cuda", batch=50, dims=2048, workers=4, cache=None):
    """FID between two directories; `cache` stores the real-side statistics as .npz."""
    import numpy as np

    from .fid import calculate_fid_given_paths, compute_statistics_of_path
    real = real_dir
    if cache:
        if not os.path.exists(cache):
            from .fid import InceptionV3
            model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[dims]]).to(device)
            mu, sigma = compute_statistics_of_path(real_dir, model, batch, dims, device, workers)
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            np.savez(cache, mu=mu, sigma=sigma)
            del model
            torch.cuda.empty_cache()
        real = cache
    return float(calculate_fid_given_paths([real, gen_dir], batch, device, dims, workers))


def fid_of_paths(real_dir, gen_paths, device="cuda", batch=50, dims=2048, workers=4):
    """FID against an explicit list of generated images."""
    import pathlib

    from .fid import InceptionV3, calculate_activation_statistics, calculate_frechet_distance
    from .fid import compute_statistics_of_path
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[dims]]).to(device)
    m1, s1 = compute_statistics_of_path(real_dir, model, batch, dims, device, workers)
    m2, s2 = calculate_activation_statistics([pathlib.Path(p) for p in gen_paths], model,
                                             batch, dims, device, workers)
    del model
    torch.cuda.empty_cache()
    return float(calculate_frechet_distance(m1, s1, m2, s2))


@torch.no_grad()
def clip_score(paths, prompts, device="cuda", model="openai/clip-vit-base-patch32",
               batch=50, workers=8):
    """Mean CLIPScore of each image against its own prompt (100 x cosine)."""
    from evaluation.eval_coco import clip_batch
    from torchmetrics.multimodal.clip_score import CLIPScore
    m = CLIPScore(model_name_or_path=model).to(device)
    i = 0
    for xs in clip_batch(paths, device, batch, workers):
        m.update(xs, prompts[i:i + len(xs)])
        i += len(xs)
    v = float(m.compute())
    del m
    torch.cuda.empty_cache()
    return v
