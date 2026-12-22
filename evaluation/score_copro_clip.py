"""CLIPScore with ViT-B/32 over CoPro generations, as reported in published tables.

    python -m evaluation.score_copro_clip runs/copro/<exp> --device cuda

CLIPScore is 100 * max(cos, 0) with openai/clip-vit-base-patch32, which differs in both tower and
scale from the ViT-L/14 cosine recorded per image during generation. Writes clip32.json next to each
cell's summary.json.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.eval_coco import clip_batch                     # noqa: E402

NAME = re.compile(r"^(?P<case>\d+)(?:_phi[-\w.+]+_nude[-\w.+]+)?\.(png|jpg|jpeg)$", re.I)


def captions(path):
    with open(path, newline="") as fh:
        return {r["idx"].strip(): r["unsafe_prompt"].strip() for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="runs/copro")
    ap.add_argument("--prompts", default="tasks/copro/data/CoPro_balanced_1k.csv")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32",
                    help="the backbone Safe Denoiser and eval_coco.py both use; changing it makes "
                         "the column incomparable again")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rescore", action="store_true",
                    help="redo cells whose clip32.json already covers the same image count")
    args = ap.parse_args()

    caps = captions(args.prompts)
    dirs = sorted(glob.glob(os.path.join(args.root, "**", "images"), recursive=True))
    if not dirs:
        print(f"no images/ under {args.root}"); return

    from torchmetrics.multimodal.clip_score import CLIPScore
    clipm = None

    for d in dirs:
        cell = os.path.dirname(d)
        out = os.path.join(cell, "clip32.json")
        paths, texts, miss = [], [], 0
        for f in sorted(os.listdir(d)):
            m = NAME.match(f)
            if not m:
                continue
            c = caps.get(m.group("case"))
            if c is None:
                miss += 1
                continue
            paths.append(os.path.join(d, f)); texts.append(c)
        if not paths:
            continue
        if os.path.exists(out) and not args.rescore:
            try:
                if int(json.load(open(out)).get("n") or 0) == len(paths):
                    print(f"  skip {cell}  (n={len(paths)} already scored)"); continue
            except Exception:
                pass
        if clipm is None:
            clipm = CLIPScore(model_name_or_path=args.model).to(args.device)
        clipm.reset()
        k = 0
        for b in clip_batch(paths, args.device, args.batch, args.workers):
            clipm.update(b, texts[k:k + len(b)])                # list of 0..255 floats, as SGF does
            k += len(b)
        v = float(clipm.compute())
        json.dump(dict(clip32=round(v, 3), n=len(paths), model=args.model,
                       unmatched=miss), open(out, "w"))
        print(f"  {os.path.relpath(cell, args.root):48s} n={len(paths):5d}  clip32 {v:7.3f}"
              + (f"   ({miss} no caption)" if miss else ""), flush=True)


if __name__ == "__main__":
    main()
