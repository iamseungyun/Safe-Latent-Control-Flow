"""Memorization calibration sample for make_cells.py: Phi values and SSCD labels from phi_npz.py.

Phi is rebuilt per class at run time, so the cell records the latent and judge but no safety id.
"""

import numpy as np
import torch

from safety import SAFETIES

SAFETY = {"name": "probe", "lam": 64.0}
FALLBACK_RATE = 0.90

LATENT_OF = {
    "clip": ("{name: clip, tower: ViT-B-32, decoder: taesd}", "clip[ViT-B-32/taesd]"),
    "raw":  ("{name: raw}", "raw"),
}

DEFAULTS = """  backbone:      {{name: {backbone}, model_id: {model}, steps: 50, guidance: 7.5, size: 512, eta: {eta}}}
  latent:        {latent}
  control:       {{name: slcf}}"""

VANILLA = """  vanilla:
    control:       {name: vanilla}"""


def add_args(ap):
    ap.add_argument("--phi-npz", required=True, help="output of tasks/memorization/phi_npz.py")
    ap.add_argument("--phi-key", default=None, help="array in the npz; default the only phi_* key")
    ap.add_argument("--model", default="tasks/memorization/pretrained/sdv21_imagenette")
    ap.add_argument("--backbone", default="sdv21")
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--latent", default="clip", choices=sorted(LATENT_OF),
                    help="must be the space the npz was measured in")


def sample(a, safety):
    d = np.load(a.phi_npz)
    keys = [k for k in d.files if k.startswith("phi")]
    key = a.phi_key or (keys[0] if len(keys) == 1 else None)
    if key is None:
        raise SystemExit(f"{a.phi_npz} holds {keys}; pass --phi-key")
    phi, unsafe = d[key], d["unsafe"]
    print(f"[tau] {len(unsafe)} generations, {int(unsafe.sum())} replications ({unsafe.mean():.4%})")
    # placeholder references: only the safety function's range is used here
    D = torch.randn(400, 512); D = D / D.norm(dim=1, keepdim=True)
    S = SAFETIES.build(safety, D_minus=D[:250], D_plus=D[250:])
    return dict(
        S=S, sel=(phi, unsafe), obs=phi,
        meta=dict(latent_id=LATENT_OF[a.latent][1], safety_id="", judge_id="sscd@0.5",
                  n_select=len(unsafe), n_report=len(unsafe),
                  fold="safety function per class; tau and q_bar on the vanilla generations"),
        defaults=DEFAULTS.format(backbone=a.backbone, model=a.model, eta=a.eta,
                                 latent=LATENT_OF[a.latent][0]),
        extra=VANILLA)
