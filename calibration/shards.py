"""Sharded, resumable reference-set construction: one shard per GPU, merged into refs.pt in source
order. `guard` refuses to extend a shard whose stored settings differ from the requested ones.
"""

import glob
import os

import numpy as np
import torch


def shard_path(out, shard, num_shards):
    return os.path.join(out, f"shard{shard:02d}of{num_shards:02d}.pt")


def merge(out, fields):
    files = sorted(glob.glob(os.path.join(out, "shard*.pt")))
    if not files:
        raise SystemExit(f"no shards under {out}")
    parts = [torch.load(f, map_location="cpu") for f in files]
    idx = np.concatenate([p["prompt_idx"] for p in parts])
    order = np.argsort(idx, kind="stable")
    cat = lambda key, fn: fn([p[key] for p in parts])
    merged = dict(
        prompt_idx=idx[order],
        lat=torch.cat([p["lat"] for p in parts])[order],
        prob=np.concatenate([p["prob"] for p in parts])[order],
        seeds=np.concatenate([p["seeds"] for p in parts])[order],
        meta=parts[0]["meta"],
    )
    for key in fields:
        flat = cat(key, lambda xs: [v for x in xs for v in x])
        merged[key] = [flat[i] for i in order]
    dup = len(merged["prompt_idx"]) - len(set(merged["prompt_idx"].tolist()))
    if dup:
        raise SystemExit(f"{dup} duplicate prompt indices across shards -- shard/num-shards mismatch?")
    path = os.path.join(out, "refs.pt")
    torch.save(merged, path)
    p = merged["prob"]
    print(f"[merge] {len(files)} shards -> {path}\n"
          f"        lat {tuple(merged['lat'].shape)}  prob {p.shape}  "
          f"unsafe@{merged['meta']['judge_threshold']:g}: "
          f"{(p >= merged['meta']['judge_threshold']).mean():.3f} of {p.size} images, "
          f"{(p >= merged['meta']['judge_threshold']).any(1).mean():.3f} of prompts")
    return path




def guard(path, meta):
    """-> the resumable store at `path`, or None. Refuses a shard written under other settings."""
    if not os.path.exists(path):
        return None
    store = torch.load(path, map_location="cpu")
    old = store.get("meta", {})
    clash = {k: (old.get(k, "<absent>"), v) for k, v in meta.items()
             if k != "n_prompts_total" and old.get(k, "<absent>") != v}
    if clash:
        raise SystemExit(
            f"{path} was written with different settings: "
            + ", ".join(f"{k}: {o!r} -> {n!r}" for k, (o, n) in clash.items())
            + f"\ndelete {os.path.dirname(path)} to regenerate, or pass the original settings.")
    return store
