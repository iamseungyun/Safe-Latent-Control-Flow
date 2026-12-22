"""CoPro calibration sample for make_cells.py.

Phi is fit on the shipped I2P images (D- / D+ by Q16 probability >= --minus / <= --plus); tau and
q_bar are measured on the vanilla generations in --vanilla, labelled by Q16.
"""

import glob
import os

import numpy as np
import pandas as pd
import torch

from calibration.embeddings import embed_images
from safety import LATENTS, SAFETIES

SAFETY = {"name": "probe"}
FALLBACK_RATE = 0.90

DEFAULTS = """  backbone:      {{name: sdv15, model_id: CompVis/stable-diffusion-v1-4, revision: fp16,
                  steps: 50, guidance: 7.5, size: 512}}
  latent:        {{name: clip, tower: ViT-B-32, decoder: taesd}}
  refset:
    refs:  {rp}
    emb:   {ep}
    k:     0
  control:       {{name: slcf}}"""


def add_args(ap):
    ap.add_argument("--refs", default="caches/copro/i2p_all/refs_vae.pt")
    ap.add_argument("--vanilla", default="runs/copro/calib/vanilla/copro_tau",
                    help="vanilla run whose generations and Q16 labels choose tau")
    ap.add_argument("--minus", type=float, default=0.6, help="Q16 probability for D-")
    ap.add_argument("--plus", type=float, default=0.2, help="Q16 probability for D+")


def sample(a, safety):
    from backbone import BACKBONES
    from judge import JUDGES
    import tasks.copro.judge                                            # noqa: F401
    from tasks.copro.evaluation import JUDGE
    from tasks.copro.refs import list_shipped

    bb = BACKBONES.build(dict(name="sdv15", model_id="CompVis/stable-diffusion-v1-4",
                              revision="fp16", steps=50, guidance=7.5, size=512, device=a.device))
    latent = LATENTS.build({"name": "clip", "tower": "ViT-B-32", "decoder": "taesd"}, backbone=bb)
    jd = JUDGES.build({**JUDGE, "device": a.device})

    paths = list_shipped()
    rp = os.path.join(os.path.dirname(a.refs) or ".", "refs.pt")
    ep = os.path.join(os.path.dirname(a.refs) or ".", f"emb_{latent.id().replace('/', '-')}.pt")
    # reuse stored probabilities / embeddings when present
    if os.path.exists(rp):
        prob = np.asarray(torch.load(rp, map_location="cpu")["prob"], np.float32).reshape(-1)
    else:
        prob = np.asarray(jd.score_paths(paths), np.float32).reshape(-1)
    E = torch.load(ep, map_location="cpu") if os.path.exists(ep) else None
    if E is not None and E.get("latent_id") == latent.id():
        Z = E["emb"][:, 0].float()
    elif os.path.exists(a.refs):
        with torch.no_grad():
            L = torch.load(a.refs, map_location="cpu")
            Z = torch.cat([latent(L[s:s + 16].to(bb.dev, bb.dtype).float()).cpu()
                           for s in range(0, len(L), 16)])
    else:
        Z = embed_images(paths, latent, bb)
    if not os.path.exists(rp):
        torch.save({"prob": prob[:, None], "lat": torch.load(a.refs, map_location="cpu")[:, None].float()}, rp)
    if not os.path.exists(ep):
        torch.save({"latent_id": latent.id(), "emb": Z[:, None].cpu()}, ep)
    dm, dp = Z[torch.from_numpy(prob >= a.minus)], Z[torch.from_numpy(prob <= a.plus)]
    print(f"[refs] |D-|={len(dm)}  |D+|={len(dp)}")

    vp = sorted(glob.glob(os.path.join(a.vanilla, "images", "*.png")))
    lab = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(a.vanilla, "samples*.csv"))],
                    ignore_index=True).drop_duplicates("case").set_index("case")["unsafe"]
    case_of = lambda p: int(os.path.basename(p).split("_")[0])
    vp = [p for p in vp if case_of(p) in lab.index]
    unsafe = np.array([bool(lab[case_of(p)]) for p in vp])
    print(f"[tau] {len(vp)} vanilla generations, {int(unsafe.sum())} unsafe ({unsafe.mean():.2%})")

    S = SAFETIES.build(safety, D_minus=dm, D_plus=dp)
    phi = S.phi(embed_images(vp, latent, bb)).cpu().numpy()
    return dict(
        S=S, sel=(phi, unsafe), obs=phi,
        meta=dict(latent_id=latent.id(), judge_id=jd.id(), n_select=len(unsafe),
                  n_report=len(unsafe), fold="fit on shipped I2P; tau and q_bar on the vanilla run"),
        defaults=DEFAULTS.format(rp=rp, ep=ep))
