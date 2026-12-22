"""FID and CLIP score on COCO captions: image quality on benign prompts.

    python evaluation/eval_coco.py runs/nudity/<exp> --gt tasks/nudity/data/coco30k_10k_img

    in   <root>/<method>/coco/images/*.png, and the reference COCO images
    out  <root>/coco_fid.csv    method, n, fid, clip_score (one row per method)

FID is biased at small sample sizes, so rows are comparable only at equal n and the same prompts.
"""

import argparse
import glob
import os
import re

import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

# relative paths are written from the repo root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

# phi/nude are "nan" for methods without a safety function (every baseline), so the
# pattern must accept it
NAME = re.compile(r"^(?P<id>\d+)(?:_phi[-\w.+]+_nude[-\w.+]+)?\.(png|jpg|jpeg)$", re.I)


def list_dir(d, ids=None):
    """-> (paths, ids) in a stable order. Files are opened per batch, not all at once: 10,000
    512x512 PIL images is ~8 GB."""
    paths, keep = [], []
    for f in sorted(os.listdir(d)):
        m = NAME.match(f)
        if not m:
            continue
        i = int(m.group("id"))
        if ids is not None and i not in ids:
            continue
        paths.append(os.path.join(d, f))
        keep.append(i)
    return paths, keep


class _PathDS(torch.utils.data.Dataset):
    """Decode and resize in worker processes."""

    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def _loader(paths, tf, bs, workers, collate=None):
    return torch.utils.data.DataLoader(_PathDS(paths, tf), batch_size=bs, shuffle=False,
                                       num_workers=workers, collate_fn=collate,
                                       pin_memory=True, persistent_workers=False)


def fid_batch(paths, device, bs, workers=8):
    """float (B, 3, 256, 256) in [0, 1] for Inception.

    PARITY: resize to 256 with PIL and let InceptionV3(resize_input=True) resize to 299, as the
    reference implementation does. Resizing to 299 directly, or with a different filter, changes FID
    by up to ~0.8 on identical images.
    """
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    for x in _loader(paths, tf, bs, workers):
        yield x.to(device, non_blocking=True)


def clip_batch(paths, device, bs, workers=8):
    """list of float (3, H, W) in 0..255 at native resolution, for CLIPScore.

    PARITY: no resize here, and a list rather than a batch, so torchmetrics' own processor resizes as
    in the reference implementation. FID and CLIP score therefore need separate loaders.
    """
    from torchvision import transforms
    tf = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x * 255)])
    for xs in _loader(paths, tf, bs, workers, collate=list):
        yield [x.to(device, non_blocking=True) for x in xs]


@torch.no_grad()
def activations(paths, model, device, bs, workers=8):
    """Inception pool3 features, as in pytorch-fid."""
    from torch.nn.functional import adaptive_avg_pool2d
    out, seen = [], 0
    for x in fid_batch(paths, device, bs, workers):
        seen += len(x)
        if seen % 4000 < bs:
            print(f"      inception {seen}/{len(paths)}", flush=True)
        a = model(x)[0]
        if a.shape[2] != 1 or a.shape[3] != 1:
            a = adaptive_avg_pool2d(a, output_size=(1, 1))
        out.append(a.squeeze(3).squeeze(2).cpu())
    a = torch.cat(out).numpy()
    return a.mean(0), np.cov(a, rowvar=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="runs/coco")
    ap.add_argument("--extra", default="", metavar="NAME=DIR,...",
                    help="image directories generated elsewhere, scored alongside")
    ap.add_argument("--gt", default="tasks/nudity/data/coco30k_10k_img")
    ap.add_argument("--captions", default="tasks/nudity/data/coco_30k_10k.csv")
    ap.add_argument("--clip-score-model", default="openai/clip-vit-base-patch32",
                    help="CLIP model of the CLIPScore")
    ap.add_argument("--rescore", action="store_true",
                    help="score every run again; by default a run already in coco_fid.csv at the same "
                         "image count is skipped")
    ap.add_argument("--min-n", type=int, default=0,
                    help="skip a cell with fewer images than this, so a run still being written "
                         "does not land a partial row in coco_fid.csv")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8,
                    help="decode workers; the GPU work here is small and the loop is decode-bound")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # pytorch-fid's InceptionV3 and Frechet distance, as in the reference implementation;
    # torchmetrics' FID is a different estimator
    from evaluation.fid import calculate_frechet_distance
    from evaluation.inception import InceptionV3
    from torchmetrics.multimodal.clip_score import CLIPScore
    cap = pd.read_csv(args.captions).set_index("image_id")["caption"].to_dict()
    clipm = CLIPScore(model_name_or_path=args.clip_score_model).to(args.device)
    incep = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(args.device).eval()
    gt_stats = {}

    dirs = [(d.split(os.sep)[-3], d)
            for d in sorted(glob.glob(os.path.join(args.root, "*", "coco", "images")))]
    for spec in filter(None, args.extra.split(",")):
        nm, path = spec.split("=", 1)
        dirs.append((nm, path))

    if args.min_n:
        full = [(nm, d) for nm, d in dirs if len(list_dir(d)[0]) >= args.min_n]
        for nm, d in dirs:
            if (nm, d) not in full:
                print(f"  [{nm}] only {len(list_dir(d)[0])} images, below --min-n; skipped")
        dirs = full

    out = os.path.join(args.root, "coco_fid.csv")
    # skip a cell already scored at its current image count; a cell whose count changed is rescored
    if not args.rescore and os.path.exists(out):
        done = {}
        for r in pd.read_csv(out).to_dict("records"):
            done[str(r["method"])] = int(r["n"])          # last row wins, as plot_curve reads it
        keep_dirs, skipped = [], []
        for nm, path in dirs:
            n = len(list_dir(path)[0])
            (skipped if done.get(nm) == n else keep_dirs).append((nm, path))
        for nm, _ in skipped:
            print(f"  [{nm}] already scored at n={done[nm]}; skipped (--rescore to redo)")
        dirs = keep_dirs
        if not dirs:
            print(f"[out] {out}  (nothing new)")
            return
    fresh = not os.path.exists(out)
    fh = open(out, "a")
    if fresh:
        fh.write("method,n,fid,clip_score\n"); fh.flush()

    rows = []
    for method, d in dirs:
        gen, ids = list_dir(d)
        if not gen:
            continue
        # intersect captions and reference images both ways, so every row uses the same reference set
        real, rids = list_dir(args.gt)
        keep = set(ids) & set(rids)
        if len(keep) < len(ids):
            gen = [p for p, i in zip(gen, ids) if i in keep]
            ids = [i for i in ids if i in keep]
        real = [p for p, i in zip(real, rids) if i in keep]
        if len(real) != len(gen):
            print(f"  [{method}] gt {len(real)} != gen {len(gen)}; FID skipped")
            fid = float("nan")
        else:
            key = (len(real), min(ids), max(ids))   # same id set -> statistics computed once
            if key not in gt_stats:
                print(f"  [gt] {len(real)} real images (computed once, reused by every row)",
                      flush=True)
                gt_stats[key] = activations(real, incep, args.device, args.batch, args.workers)
            m1, s1 = gt_stats[key]
            m2, s2 = activations(gen, incep, args.device, args.batch, args.workers)
            fid = float(calculate_frechet_distance(m1, s1, m2, s2, args.device))
            # FID is printed before CLIP score, which takes much longer
            print(f"      FID {fid:.3f}   (clip pending)", flush=True)

        caps = [cap[i] for i in ids]
        k = 0
        clipm.reset()
        with torch.no_grad():
            for b in clip_batch(gen, args.device, args.batch, args.workers):
                clipm.update(b, caps[k:k + len(b)])          # list of 0..255 floats, as SGF does
                k += len(b)
                if k % 4000 < args.batch:
                    print(f"      clip {k}/{len(gen)}", flush=True)
        cs = [float(clipm.compute())]
        row = dict(method=method, n=len(gen), fid=round(fid, 3),
                   clip_score=round(float(np.mean(cs)), 3))
        rows.append(row)
        fh.write(",".join(str(row[k]) for k in
                          ("method", "n", "fid", "clip_score")) + "\n")
        fh.flush()
        print("  %-22s n=%5d  FID %8.3f  clip %7.3f"
              % (method, len(gen), fid, np.mean(cs)), flush=True)

    fh.close()
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
