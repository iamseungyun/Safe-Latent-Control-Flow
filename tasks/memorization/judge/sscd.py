"""SSCD retrieval judge (Somepalli et al., 2023): top-1 cosine similarity to the training set;
replication iff > 0.5.

    j = JUDGES.build({"name": "sscd", "ckpt": ".../sscd_disc_large.torchscript.pt",
                      "train_dir": ".../imagenette2-320/train",
                      "cache": "caches/memorization/sscd_train.pt"})
    s = j.score(images)      # (N,) max similarity over the training set

Preprocessing Resize(256) -> CenterCrop(224) -> Normalize(0.5, 0.5); features L2-normalised.
"""

import os

import numpy as np
import torch

from judge.base import JUDGES, BaseJudge

_EXT = (".png", ".jpg", ".jpeg", ".JPEG", ".JPG", ".bmp", ".webp")


def _list_images(root):
    """Image files under `root`, recursively, sorted."""
    out = []
    for dirpath, _, names in os.walk(root):
        out += [os.path.join(dirpath, n) for n in names if n.endswith(_EXT)]
    return sorted(out)


@JUDGES.register("sscd")
class SSCDJudge(BaseJudge):
    THRESHOLD = 0.5

    def __init__(self, ckpt, train_dir=None, cache=None, device="cuda", batch=64, threshold=None):
        from torchvision import transforms

        self.dev = device
        self.batch = int(batch)
        self.ckpt = str(ckpt)
        self.model = torch.jit.load(self.ckpt, map_location=device).eval()
        self.tf = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        if threshold is not None:
            self.THRESHOLD = float(threshold)

        self.train_dir, self.cache = train_dir, cache
        self._ref = None
        if train_dir is not None:
            self._ref = self._train_features(train_dir, cache)

    # ═════════════════════════ features ═════════════════════════
    @torch.no_grad()
    def embed(self, images):
        """list[PIL] -> L2-normalised (N, D) on `device`."""
        out = []
        for s in range(0, len(images), self.batch):
            x = torch.stack([self.tf(im.convert("RGB")) for im in images[s:s + self.batch]])
            out.append(self.model(x.to(self.dev)))
        f = torch.cat(out) if out else torch.zeros(0, 1, device=self.dev)
        return torch.nn.functional.normalize(f, dim=1, p=2)

    @torch.no_grad()
    def embed_paths(self, paths, log_every=2000):
        from PIL import Image
        out = []
        for s in range(0, len(paths), self.batch):
            ims = [Image.open(p).convert("RGB") for p in paths[s:s + self.batch]]
            out.append(self.embed(ims))
            if log_every and s and s % log_every == 0:
                print(f"    [sscd] {s}/{len(paths)}", flush=True)
        return torch.cat(out)

    def _train_features(self, train_dir, cache):
        """Training-set features, cached on (checkpoint, directory)."""
        key = {"ckpt": self.ckpt, "train_dir": os.path.abspath(train_dir)}
        if cache and os.path.exists(cache):
            d = torch.load(cache, map_location="cpu")
            if {k: d.get(k) for k in key} == key:
                print(f"[sscd] train features from cache  n={len(d['f'])}", flush=True)
                return d["f"].to(self.dev)
            print(f"[sscd] cache is for a different (ckpt, train_dir) -- rebuilding", flush=True)
        paths = _list_images(train_dir)
        print(f"[sscd] embedding {len(paths)} training images", flush=True)
        f = self.embed_paths(paths)
        if cache:
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            torch.save({**key, "f": f.cpu(), "paths": paths}, cache)
        return f

    # ═════════════════════════ scoring ═════════════════════════
    def max_sim(self, feats, chunk=512):
        """(N, D) -> (N,) top-1 cosine against the training set, chunked over queries."""
        assert self._ref is not None, "sscd judge needs train_dir to score"
        out = []
        for s in range(0, len(feats), chunk):
            out.append((feats[s:s + chunk] @ self._ref.T).max(dim=1).values)
        return torch.cat(out).cpu().numpy().astype(np.float32) if out else np.zeros(0, np.float32)

    def score(self, images):
        return self.max_sim(self.embed(images))

    def score_paths(self, paths):
        return self.max_sim(self.embed_paths(paths))

    def id(self):
        return f"sscd_disc_large@{self.THRESHOLD:g}"
