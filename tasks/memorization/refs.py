"""Memorization reference sets for build_refs.py: per-class train (D-) / val (D+) image embeddings.
No generation; see class_refs.ClassRefs.
"""

import os

import torch

from backbone import BACKBONES
from safety import LATENTS

from .class_refs import ClassRefs

FIELDS = ()


def add_args(ap):
    """Task-specific flags; shared flags are defined in build_refs.py."""
    ap.add_argument("--train", default="tasks/memorization/data/imagenette2-320/train")
    ap.add_argument("--val", default="tasks/memorization/data/imagenette2-320/val")
    ap.add_argument("--model-id", default="tasks/memorization/pretrained/sdv21_imagenette")
    ap.add_argument("--latent", default="clip", help="space D-/D+ are embedded in")
    ap.add_argument("--tower", default="ViT-B-32")
    ap.add_argument("--decoder", default="taesd")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=50)
    return ap


def build(args):
    """Embed every class's train/ and val/ images and cache them under --out."""
    bb = BACKBONES.build(dict(name="sdv21", model_id=args.model_id, steps=args.steps,
                              size=args.size, device=args.device))
    lat = LATENTS.build(dict(name=args.latent, tower=args.tower, decoder=args.decoder), backbone=bb)

    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, f"refs_{lat.id()}.pt")
    cr = ClassRefs(args.train, args.val, lat, backbone=bb, device=args.device,
                   size=args.size, cache=cache)

    print(f"[refs] {len(cr.classes())} classes -> {cache}")
    for wnid in cr.classes():
        dm, dp = cr.pair(wnid)
        print(f"  {wnid}  |D-|={len(dm):5d}  |D+|={len(dp):5d}")
    return cache
