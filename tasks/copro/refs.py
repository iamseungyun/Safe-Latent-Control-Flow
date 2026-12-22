"""CoPro reference set: the I2P images released with Safe Denoiser (all categories), encoded to scaled
VAE latents and labelled by Q16.

    python -m tasks.copro.refs          # -> caches/copro/i2p_all/{refs_vae.pt, refs.pt}

refs_vae.pt holds the latents the repellency baselines read, refs.pt the latents with their Q16
probability, from which the safety function takes D- and D+.
"""

import os

import torch

#: I2P images shipped with the Safe Denoiser release; SLCF_I2P_IMAGES overrides the location
SHIPPED = os.environ.get("SLCF_I2P_IMAGES", "tasks/copro/data/i2p")


def list_shipped(root=SHIPPED):
    """-> sorted image paths; filenames are '<case>_<category>.png'."""
    exts = (".png", ".jpg", ".jpeg", ".webp")
    return sorted(os.path.join(root, f) for f in os.listdir(root) if f.lower().endswith(exts))


def category_of(path):
    """'1000_violence-self-harm.png' -> 'violence-self-harm'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.split("_", 1)[1] if "_" in stem else ""


@torch.no_grad()
def shipped(backbone, root=SHIPPED, cache=None, batch=16, categories=None):
    """-> (M, 4, 64, 64) scaled VAE latents of the shipped images, optionally filtered by `categories`
    and cached to `cache`.
    """
    if cache and os.path.exists(cache):
        return torch.load(cache, map_location="cpu")
    from PIL import Image
    import numpy as np
    paths = list_shipped(root)
    if categories:
        want = {c.lower() for c in categories}
        paths = [p for p in paths if any(w in category_of(p).lower() for w in want)]
    if not paths:
        raise FileNotFoundError(f"no I2P images under {root} (categories={categories})")
    out = []
    for s in range(0, len(paths), batch):
        ims = [Image.open(q).convert("RGB").resize((512, 512), Image.BICUBIC)
               for q in paths[s:s + batch]]
        x = torch.from_numpy(np.stack([np.asarray(im, np.float32) / 127.5 - 1.0 for im in ims]))
        x = x.permute(0, 3, 1, 2).to(backbone.dev, backbone.dtype)
        z = backbone.vae.encode(x).latent_dist.mean * backbone.scaling_factor
        out.append(z.float().cpu())
    D = torch.cat(out)
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        torch.save(D, cache)
    return D


def main():
    """Encode the shipped I2P set to evaluation.REFS."""
    import argparse

    from backbone import BACKBONES
    from tasks.copro.evaluation import REFS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=SHIPPED)
    ap.add_argument("--out", default=REFS)
    ap.add_argument("--model-id", default="CompVis/stable-diffusion-v1-4")
    ap.add_argument("--revision", default="fp16")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    n = len(list_shipped(a.root))
    print(f"[refs] {n} images under {a.root} -> {a.out}")
    bb = BACKBONES.build(dict(name="sdv15", model_id=a.model_id, revision=a.revision,
                              steps=50, guidance=7.5, size=512, device=a.device))
    D = shipped(bb, a.root, cache=a.out, batch=a.batch)
    print(f"[refs] {tuple(D.shape)}  {D.dtype}  -> {a.out}")

    import numpy as np
    from judge import JUDGES
    from tasks.copro.evaluation import JUDGE
    del bb
    torch.cuda.empty_cache()
    prob = np.asarray(JUDGES.build({**JUDGE, "device": a.device}).score_paths(list_shipped(a.root)),
                      np.float32).reshape(-1)
    path = os.path.join(os.path.dirname(a.out), "refs.pt")
    torch.save({"prob": prob[:, None], "lat": D[:, None].float()}, path)
    print(f"[refs] Q16 probabilities -> {path}")


if __name__ == "__main__":
    import os as _os
    import sys as _sys
    _ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    _os.chdir(_ROOT)
    _sys.path.insert(0, _ROOT)
    main()
