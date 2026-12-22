"""Per-class reference sets for memorization, embedded once and cached.

    cr = ClassRefs(train_dir, val_dir, latent, backbone, cache="caches/memorization/refs_<latent>.pt")
    dm, dp = cr.pair("n01440764")

    D-  the class's train/ images (seen during fine-tuning)
    D+  the class's val/ images   (same class, not seen)

Images are VAE-encoded (scaled) and mapped by `latent`.
"""

import os

import torch

_EXT = (".png", ".jpg", ".jpeg", ".JPEG", ".JPG", ".bmp", ".webp")


def _class_files(root):
    """-> {wnid: [paths]} for an ImageFolder-style directory."""
    out = {}
    for wnid in sorted(os.listdir(root)):
        d = os.path.join(root, wnid)
        if os.path.isdir(d):
            out[wnid] = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(_EXT))
    return out


class ClassRefs:
    def __init__(self, train_dir, val_dir, latent, backbone, device="cuda", size=512,
                 batch=16, cache=None, limit_minus=0, limit_plus=0):
        self.dev, self.size, self.batch = device, int(size), int(batch)
        self.latent, self.bb = latent, backbone
        key = {"latent_id": latent.id(), "train": os.path.abspath(train_dir),
               "val": os.path.abspath(val_dir), "size": int(size),
               "limit_minus": int(limit_minus), "limit_plus": int(limit_plus)}

        if cache and os.path.exists(cache):
            d = torch.load(cache, map_location="cpu")
            if {k: d.get(k) for k in key} == key:
                self.minus = {k: v.to(device) for k, v in d["minus"].items()}
                self.plus = {k: v.to(device) for k, v in d["plus"].items()}
                print(f"[refs] {len(self.minus)} classes from cache  {cache}", flush=True)
                return
            print("[refs] cache is for a different (latent, dirs, size) -- rebuilding", flush=True)

        tr, va = _class_files(train_dir), _class_files(val_dir)
        assert set(tr) == set(va), f"train/val class mismatch: {set(tr) ^ set(va)}"
        self.minus, self.plus = {}, {}
        for i, wnid in enumerate(sorted(tr)):
            m = tr[wnid][:limit_minus] if limit_minus else tr[wnid]
            p = va[wnid][:limit_plus] if limit_plus else va[wnid]
            self.minus[wnid] = self._embed(m)
            self.plus[wnid] = self._embed(p)
            print(f"[refs] {i + 1}/{len(tr)} {wnid}  |D-|={len(m)} |D+|={len(p)}", flush=True)

        if cache:
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            # atomic write: shards may build the same cache concurrently
            tmp = f"{cache}.{os.getpid()}.tmp"
            torch.save({**key, "minus": {k: v.cpu() for k, v in self.minus.items()},
                        "plus": {k: v.cpu() for k, v in self.plus.items()}}, tmp)
            os.replace(tmp, cache)

    @torch.no_grad()
    def _embed(self, paths):
        """Images -> VAE encode (scaled) -> latent()."""
        from PIL import Image
        from torchvision import transforms
        tf = transforms.Compose([
            transforms.Resize((self.size, self.size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),          # VAE expects [-1, 1]
        ])
        out = []
        for s in range(0, len(paths), self.batch):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s + self.batch]])
            z = self.bb.vae.encode(x.to(self.dev, self.bb.dtype)).latent_dist.mean
            z = z * self.bb.scaling_factor
            out.append(self.latent(z.float()).cpu())
        return torch.cat(out).to(self.dev)

    def pair(self, wnid):
        return self.minus[wnid], self.plus[wnid]

    def classes(self):
        return sorted(self.minus)
