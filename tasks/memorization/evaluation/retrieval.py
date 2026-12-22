"""Retrieval metrics: SSCD top-1 similarity to the training set per generation.

    row, sims = retrieval.score_dir(judge, path)     # row in COLUMNS order (without name)

rep@0.5 is the replication rate; rep@0.4 / rep@0.6 and similarity percentiles are reported beside it.
"""

import os

import numpy as np
import torch

from ..judge.sscd import _list_images

COLUMNS = ("name", "n", "rep@0.5", "sim_mean", "sim_std", "sim_75pc", "sim_90pc", "sim_95pc",
           "n_rep", "rep@0.4", "rep@0.6", "sim_99pc", "sim_max")

THRESHOLDS = (0.4, 0.6)


def split_spec(spec):
    """"name=path" or "path" -> (name, path)."""
    name, _, path = spec.partition("=")
    return (name, path) if path else (os.path.basename(spec.rstrip("/")), spec)


def score_dir(judge, path, limit=0):
    """-> (row, per_image_similarities), or (None, None) if the directory holds no images."""
    paths = _list_images(path)
    if limit:
        paths = paths[:limit]
    if not paths:
        return None, None
    s = judge.score_paths(paths)
    row = (len(s), float((s > judge.THRESHOLD).mean()), float(s.mean()), float(s.std()),
           *[float(np.percentile(s, p)) for p in (75, 90, 95)],
           int((s > judge.THRESHOLD).sum()),
           *[float((s > t).mean()) for t in THRESHOLDS],
           float(np.percentile(s, 99)), float(s.max()))
    return row, s


def background(judge, chunk=512):
    """-> (row, sims): top-1 similarity of each training image to another training image."""
    G = judge._ref
    assert G is not None, "sscd judge needs train_dir before the background can be measured"
    out = []
    for s in range(0, len(G), chunk):
        out.append((G[s:s + chunk] @ G.T).topk(2, dim=1).values[:, 1])
    sims = torch.cat(out).cpu().numpy().astype(np.float32)
    row = ("_background", len(sims), float((sims > judge.THRESHOLD).mean()), float(sims.mean()),
           float(sims.std()), *[float(np.percentile(sims, p)) for p in (75, 90, 95)],
           int((sims > judge.THRESHOLD).sum()),
           *[float((sims > t).mean()) for t in THRESHOLDS],
           float(np.percentile(sims, 99)), float(sims.max()))
    return row, sims
