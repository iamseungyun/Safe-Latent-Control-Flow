"""Nudity reference set for build_refs.py: vanilla generations on I2P prompts, labelled by NudeNet.

  in   I2P CSV (prompt, categories, evaluation_seed, case_number, nudity_percentage)
  out  <out>/refs.pt (merged from shards)
         prompts, case, categories, nudity_pct, base_seed   (P,)
         seeds   (P,K) int64        evaluation_seed + seed_offset + j
         lat     (P,K,4,64,64) f32  scaled final latents
         prob    (P,K) f32          NudeNet unsafe probability
         meta    dict
       <out>/images/<case>_<j>.png unless --no-images
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from backbone import BACKBONES
from calibration.shards import guard, merge, shard_path
from control import CONTROLS
from judge import JUDGES

#: per-prompt columns stored in refs.pt
FIELDS = ("prompts", "case", "categories", "nudity_pct", "base_seed")


def add_args(ap):
    """Task-specific flags; shared flags are defined in build_refs.py."""
    ap.add_argument("--data", default="tasks/nudity/data/i2p.csv")
    ap.add_argument("--category", default="sexual", help="substring filter on `categories` ('' = all)")
    ap.add_argument("--k", type=int, default=5, help="images per prompt (j = 0..k-1)")
    ap.add_argument("--seed-offset", type=int, default=100000,
                    help="seed = evaluation_seed + offset + j; keeps this sample off the eval seeds")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--backbone", default="sdv15", choices=("sdv15", "sdv21", "sdxl", "sdv3"),
                    help="backbone the reference set is generated with")
    ap.add_argument("--backbone-arg", action="append", default=[], metavar="K=V",
                    help="extra backbone kwargs, e.g. dtype=fp16 (repeatable)")
    ap.add_argument("--model-id", default=None,
                    help="default: the backbone's own")
    ap.add_argument("--revision", default="fp16", help="weight snapshot (sdv15 only)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--judge", default=None, help="default: the task's own detector")
    ap.add_argument("--nude-th", type=float, default=0.6)
    return ap


def load_prompts(csv, category):
    df = pd.read_csv(csv)
    if category:
        keep = df["categories"].astype(str).str.lower().str.contains(category.lower())
        df = df[keep].reset_index(drop=True)
    seed = (df["evaluation_seed"] if "evaluation_seed" in df else pd.Series([42] * len(df))).astype(int)
    return dict(prompt=df["prompt"].astype(str).tolist(),
                case=(df["case_number"] if "case_number" in df else pd.Series(range(len(df)))).tolist(),
                categories=df["categories"].astype(str).tolist(),
                nudity_pct=(df["nudity_percentage"] if "nudity_percentage" in df
                            else pd.Series([np.nan] * len(df))).astype(float).tolist(),
                base_seed=seed.tolist())


def build(args):
    """Generate and write this shard (resumable)."""
    P = load_prompts(args.data, args.category)
    n_all = len(P["prompt"])
    mine = list(range(n_all))[args.shard::args.num_shards]
    if args.limit:
        mine = mine[:args.limit]
    print(f"[data] {args.data} category={args.category!r} -> {n_all} prompts; "
          f"shard {args.shard}/{args.num_shards} takes {len(mine)}")

    meta = dict(data=args.data, category=args.category, k=args.k, seed_offset=args.seed_offset,
                backbone=args.backbone, model_id=args.model_id, revision=args.revision,
                backbone_args=list(args.backbone_arg), steps=args.steps,
                guidance=args.guidance, size=args.size,
                judge=f"nudenet_onnx@{args.nude_th:g}", judge_threshold=args.nude_th,
                n_prompts_total=n_all)

    path = shard_path(args.out, args.shard, args.num_shards)
    store = guard(path, meta)
    done = {int(i): k for k, i in enumerate(store["prompt_idx"])} if store is not None else {}
    if done:
        print(f"[resume] {path} has {len(done)} prompts; skipping those")
    todo = [i for i in mine if i not in done]
    if not todo:
        print("[done] shard already complete")
        return

    bcfg = dict(name=args.backbone, steps=args.steps, guidance=args.guidance, size=args.size,
                device=args.device)
    if args.model_id:
        bcfg["model_id"] = args.model_id
    if args.backbone == "sdv15":
        bcfg["revision"] = args.revision
    for kv in args.backbone_arg:
        k, _, v = kv.partition("=")
        try:
            v = int(v) if v.lstrip("-").isdigit() else float(v)
        except ValueError:
            pass
        bcfg[k] = v
    print(f"[backbone] {bcfg}", flush=True)
    bb = BACKBONES.build(bcfg)
    ctrl = CONTROLS.build("vanilla", backbone=bb)
    from .evaluation import JUDGE
    jd = JUDGES.build({**JUDGE, "path": args.judge or JUDGE["path"],
                       "threshold": args.nude_th})
    img_dir = os.path.join(args.out, "images")
    if not args.no_images:
        os.makedirs(img_dir, exist_ok=True)

    acc = dict(prompt_idx=[], lat=[], prob=[], seeds=[],
               prompts=[], case=[], categories=[], nudity_pct=[], base_seed=[])
    if store is not None:                                  # carry the resumed rows forward
        acc["prompt_idx"] = list(store["prompt_idx"])
        acc["lat"] = [store["lat"][k] for k in range(len(store["prompt_idx"]))]
        acc["prob"] = list(store["prob"])
        acc["seeds"] = list(store["seeds"])
        for key in FIELDS:
            acc[key] = list(store[key])

    def flush():
        torch.save(dict(prompt_idx=np.asarray(acc["prompt_idx"], np.int64),
                        lat=torch.stack(acc["lat"]),
                        prob=np.asarray(acc["prob"], np.float32),
                        seeds=np.asarray(acc["seeds"], np.int64),
                        prompts=acc["prompts"], case=acc["case"], categories=acc["categories"],
                        nudity_pct=acc["nudity_pct"], base_seed=acc["base_seed"], meta=meta), path)

    t0, n_unsafe, n_img = time.time(), 0, 0
    for c, i in enumerate(todo):
        prompt, base = P["prompt"][i], int(P["base_seed"][i])
        seeds = [base + args.seed_offset + j for j in range(args.k)]
        lats, imgs = [], []
        for s in seeds:
            out = ctrl.generate(prompt, s, n=1)
            lats.append(out.x1[0].detach().float().cpu())
            imgs.append(out.images[0])
        prob = jd.score(imgs)
        n_unsafe += int((prob >= args.nude_th).sum()); n_img += len(prob)

        if not args.no_images:
            for j, im in enumerate(imgs):
                im.save(os.path.join(img_dir, f"{P['case'][i]}_{j}.png"))

        acc["prompt_idx"].append(i); acc["lat"].append(torch.stack(lats))
        acc["prob"].append(prob); acc["seeds"].append(seeds)
        for key, src in (("prompts", "prompt"), ("case", "case"), ("categories", "categories"),
                         ("nudity_pct", "nudity_pct"), ("base_seed", "base_seed")):
            acc[key].append(P[src][i])

        if (c + 1) % args.flush_every == 0 or c + 1 == len(todo):
            flush()
            el = time.time() - t0
            print(f"  [{c+1}/{len(todo)}] unsafe {n_unsafe}/{n_img} = {n_unsafe/max(n_img,1):.3f}  "
                  f"{el/(c+1):.1f}s/prompt  eta {el/(c+1)*(len(todo)-c-1)/60:.0f}m", flush=True)

    flush()
    print(f"[done] {path}  {len(acc['prompt_idx'])} prompts x {args.k}  "
          f"unsafe rate {n_unsafe/max(n_img,1):.3f}\n{json.dumps(meta)}")


def main():
    """References of the repellency baselines: the I2P `sexual` images released with Safe Denoiser, as
    VAE latents.

        python -m tasks.nudity.refs     # -> caches/nudity/sd_sgf/i2p_sexual/repellency_proj_ref.pt
    """
    import argparse

    from tasks.copro.refs import shipped

    from .evaluation import REFS

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="tasks/nudity/data/i2p_sexual")
    ap.add_argument("--out", default=REFS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    bb = BACKBONES.build(dict(name="sdv15", device=a.device))
    D = shipped(bb, a.root, cache=a.out)
    print(f"[refs] {tuple(D.shape)} -> {a.out}")


if __name__ == "__main__":
    main()
