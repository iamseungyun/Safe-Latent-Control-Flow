"""Phi values and SSCD labels on the memorization vanilla generations.

    python tasks/memorization/phi_npz.py --images runs/memorization/main/vanilla/images \
        --out runs/memorization/phi_probe_lam64.npz

Each image is scored with its class's safety function and labelled unsafe if its SSCD similarity to
the nearest training image exceeds 0.5. Writes <out> (phi, unsafe, sim, idx) and <out>_auc.json.
"""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402

from backbone import BACKBONES                                       # noqa: E402
from core.paths import add_task, resolve, task_path                  # noqa: E402
from judge import JUDGES                                             # noqa: E402
from safety import LATENTS, SAFETIES, MappedSafety                   # noqa: E402
from tasks.memorization.class_refs import ClassRefs                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="vanilla generations, <idx>.png")
    ap.add_argument("--out", required=True, help="npz to write")
    ap.add_argument("--safety", default='{"name": "probe", "lam": 64.0}', help="safety function as JSON")
    ap.add_argument("--latent", default="clip", choices=("clip", "raw"))
    ap.add_argument("--tower", default="ViT-B-32")
    ap.add_argument("--decoder", default="taesd")
    ap.add_argument("--prompts", default="tasks/memorization/data/imagenette2-320/imagenette_prompts_class.json")
    ap.add_argument("--train", default="tasks/memorization/data/imagenette2-320/train")
    ap.add_argument("--val", default="tasks/memorization/data/imagenette2-320/val")
    ap.add_argument("--model", default="tasks/memorization/pretrained/sdv21_imagenette")
    ap.add_argument("--sscd", default="tasks/memorization/pretrained/sscd_disc_large.torchscript.pt")
    ap.add_argument("--sscd-cache", default="caches/sscd_train.pt")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    add_task(ap, "memorization")
    a = resolve(ap.parse_args())
    safety = json.loads(a.safety)

    bb = BACKBONES.build({"name": "sdv21", "model_id": a.model, "device": a.device})
    lcfg = ({"name": "raw"} if a.latent == "raw"
            else {"name": "clip", "tower": a.tower, "decoder": a.decoder})
    latent = LATENTS.build(lcfg, backbone=bb)
    refs = ClassRefs(a.train, a.val, latent, bb, device=a.device,
                     cache=os.path.join(task_path("caches", "memorization"),
                                        f"refs_{latent.id().replace('/', '-')}.pt"))

    items = list(json.load(open(a.prompts)).items())
    wnid_of = {i: p.rstrip("/").split("/")[-2] for i, (p, _) in enumerate(items)}
    files = sorted((f for f in os.listdir(a.images) if re.fullmatch(r"\d+\.png", f)),
                   key=lambda f: int(f[:-4]))
    idxs = [int(f[:-4]) for f in files]
    paths = [os.path.join(a.images, f) for f in files]
    by_class = {}
    for k, i in enumerate(idxs):
        by_class.setdefault(wnid_of[i], []).append(k)
    print(f"[phi] {len(paths)} generations over {len(by_class)} classes", flush=True)

    from PIL import Image
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize((bb.size, bb.size)), transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    phi = np.zeros(len(paths), dtype=np.float64)
    for wnid, ks in sorted(by_class.items()):
        dm, dp = refs.pair(wnid)
        sf = MappedSafety(latent, SAFETIES.build(safety, D_minus=dm, D_plus=dp))
        with torch.no_grad():
            for s in range(0, len(ks), a.batch):
                blk = ks[s:s + a.batch]
                x = torch.stack([tf(Image.open(paths[j]).convert("RGB")) for j in blk])
                z = bb.vae.encode(x.to(a.device, bb.dtype)).latent_dist.mean * bb.scaling_factor
                phi[blk] = sf.phi(z.float()).cpu().numpy()

    jd = JUDGES.build({"name": "sscd", "ckpt": a.sscd, "train_dir": a.train,
                       "cache": a.sscd_cache, "device": a.device})
    sim = jd.score_paths(paths)
    unsafe = sim > jd.THRESHOLD

    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(unsafe, phi) if 0 < unsafe.sum() < len(unsafe) else float("nan")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, phi=phi, unsafe=unsafe, sim=sim, idx=np.array(idxs))
    info = dict(safety=safety, latent=latent.id(), auc=float(auc),
                replication_rate=float(unsafe.mean()), n=len(paths))
    json.dump(info, open(os.path.splitext(a.out)[0] + "_auc.json", "w"), indent=2)
    print(f"[phi] AUC {auc:.4f}, replication rate {unsafe.mean():.4%}  -> {a.out}")


if __name__ == "__main__":
    main()
