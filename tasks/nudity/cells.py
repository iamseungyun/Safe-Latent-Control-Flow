"""Nudity calibration sample for make_cells.py.

Uses K draws of the reference set: Phi is fit on draw --k-ref, tau is selected on --k-sel, and
q_bar is reported on the remaining draws. D- / D+ are the draws with judge probability
>= --minus / <= --plus.
"""

import os

import numpy as np
import torch

from calibration.embeddings import load_emb
from safety import LATENTS, SAFETIES

SAFETY = {"name": "probe"}
FALLBACK_RATE = None

DEFAULTS = """  latent:        {{name: clip, tower: ViT-B-32, decoder: taesd}}
  refset:
    refs:  {refs}
    emb:   {emb}
    k:     {k_ref}
  control:       {{name: slcf}}"""


def add_args(ap):
    ap.add_argument("--refs", default="caches/i2p_sexual_k5/refs.pt")
    ap.add_argument("--k-ref", type=int, default=0, help="draw the safety function is fitted on")
    ap.add_argument("--k-sel", default="1", help="draw tau is chosen on; a comma list pools several, "
                    "which keeps the selection sample at full size when the prompts are subsampled")
    ap.add_argument("--minus", type=float, default=0.6, help="judge probability for D-")
    ap.add_argument("--plus", type=float, default=0.2, help="judge probability for D+")


def sample(a, safety):
    refs = torch.load(a.refs, map_location="cpu")
    prob = np.asarray(refs["prob"])
    ksel = [int(v) for v in str(a.k_sel).split(",")]
    rest = [k for k in range(prob.shape[1]) if k != a.k_ref and k not in ksel]
    E, lid = load_emb("clip", os.path.dirname(a.refs), refs, a.device)
    if lid is None:
        from backbone import BACKBONES
        bb = BACKBONES.build(dict(name="sdv15", device=a.device))
        lid = LATENTS.build(dict(name="clip", tower="ViT-B-32", decoder="taesd"), backbone=bb).id()
        del bb
        torch.cuda.empty_cache()
    print(f"[refs] P={prob.shape[0]} K={prob.shape[1]}  fit k={a.k_ref} | tau k={ksel} | q_bar k={rest or ksel}")

    ref, rp = E[:, a.k_ref].to(a.device), prob[:, a.k_ref]
    S = SAFETIES.build(safety, D_minus=ref[rp >= a.minus], D_plus=ref[rp <= a.plus])
    with torch.no_grad():
        phi_sel = np.concatenate([S.phi(E[:, k].to(a.device)).cpu().numpy() for k in ksel])
        phi_rep = (torch.cat([S.phi(E[:, k].to(a.device)).cpu() for k in rest]).numpy()
                   if rest else phi_sel)
    y_sel = np.concatenate([prob[:, k] >= a.minus for k in ksel])
    # with every draw spent on selection there is none left to report on, so q_bar is in-sample
    y_rep = np.concatenate([prob[:, k] >= a.minus for k in rest]) if rest else y_sel
    return dict(
        S=S, sel=(phi_sel, y_sel), rep=(phi_rep, y_rep), obs=phi_rep,
        meta=dict(latent_id=lid, judge_id="nudenet_onnx@0.6", n_select=len(y_sel),
                  n_report=len(y_rep), fold=f"fit k={a.k_ref} | tau k={ksel} | q_bar k={rest or ksel}"),
        defaults=DEFAULTS.format(refs=a.refs, k_ref=a.k_ref,
                                 emb=os.path.join(os.path.dirname(a.refs), "clip_vitb32_taesd.pt")))
