"""Build a control and exactly the dependencies it declares in NEEDS, from a config.

    control:       {name: slcf}
    latent:        {name: clip, tower: ViT-B-32, decoder: taesd}
    refset:        {refs: caches/nudity/<set>/refs.pt, emb: <...>.pt, k: 0}
    stopping:      {name: ystar, curve: calib/nudity/ystar.csv}
    calibration:   calib/nudity/probe_shiftexp/rho0.10_eps0.10/b700.json

tau, eps and beta come only from the calibration cell, which checks that the latent, safety
function, concentration and judge match its own ids.
"""

import json
import os

import numpy as np
import torch

from control import CONTROLS
from core import paths


def load_config(path):
    """Read a .yaml or .json config. A `defaults` block is merged under every entry of `methods`.

    Task-relative paths in the config are resolved against the task directory the config file is in.
    """
    with open(path) as f:
        cfg = (json.load(f) if path.endswith(".json") else __import__("yaml").safe_load(f))
    base = cfg.pop("defaults", {}) or {}
    cfg["methods"] = {k: {**base, **(v or {})} for k, v in (cfg.get("methods") or {}).items()}
    return _resolve_paths(cfg, _task_of(path))


def _task_of(path):
    """tasks/<task>/configs/x.yaml -> "<task>"; anything else -> None (paths left alone)."""
    parts = os.path.abspath(path).replace(os.sep, "/").split("/")
    for i, p in enumerate(parts[:-2]):
        if p == "tasks" and parts[i + 2] == "configs":
            return parts[i + 1]
    return None


def _resolve_paths(node, task):
    if task is None:
        return node
    if isinstance(node, dict):
        return {k: _resolve_paths(v, task) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_paths(v, task) for v in node]
    return paths.task_path(node, task) if isinstance(node, str) else node


def load_refset(cfg, latent, device="cuda", batch=8):
    """-> (D_minus, D_plus) in the latent's space: references with judge probability >= `minus` and
    <= `plus`. The cached `emb` file is used when there is one, else `lat` of refs.pt is embedded.
    """
    k = int(cfg.get("k", 0))
    prob = np.asarray(torch.load(cfg["refs"], map_location="cpu")["prob"])[:, k]
    if cfg.get("emb") and os.path.exists(cfg["emb"]):
        d = torch.load(cfg["emb"], map_location="cpu")
        if d.get("latent_id") not in (None, latent.id()):
            raise ValueError(f"refset emb was built by {d['latent_id']!r}, not {latent.id()!r}")
        X = d["emb"][:, k].float()
    else:
        lat = torch.load(cfg["refs"], map_location="cpu")["lat"][:, k].float()
        with torch.no_grad():
            X = torch.cat([latent(lat[s:s + batch].to(device)).cpu()
                           for s in range(0, len(lat), batch)])
    dm, dp = X[prob >= float(cfg.get("minus", 0.6))], X[prob <= float(cfg.get("plus", 0.2))]
    if not len(dm) or not len(dp):
        raise ValueError(f"empty reference set: |D-|={len(dm)} |D+|={len(dp)} from {cfg['refs']}")
    return dm.to(device), dp.to(device)


def build_deps(cfg, backbone, needs=None, judge=None, refs=None):
    """-> (deps, ids), building only `needs` (by default the control's NEEDS).

    `refs` supplies an already-embedded (D_minus, D_plus) pair in place of cfg["refset"]; memorization
    uses it to swap in each class's references.
    """
    from calibration import CalibCell
    from concentration import CONCENTRATIONS
    from safety import LATENTS, SAFETIES, MappedSafety
    from stopping import STOPPINGS

    ctrl_cfg = cfg["control"]
    name = ctrl_cfg["name"] if isinstance(ctrl_cfg, dict) else ctrl_cfg
    needs = tuple(needs if needs is not None else CONTROLS.get(name).NEEDS)
    deps, ids, dev = {}, {}, getattr(backbone, "dev", "cuda")

    cell = None
    if "calibration" in needs:
        c = cfg["calibration"]
        cell = CalibCell.load(c) if isinstance(c, str) else CalibCell(**c)
        deps["calibration"], ids["calibration"] = cell, repr(cell)

    latent = inner = None
    if "safety" in needs:
        latent = LATENTS.build(cfg.get("latent", "raw"), backbone=backbone)
        dm, dp = refs if refs is not None else load_refset(cfg["refset"], latent, device=dev)
        inner = SAFETIES.build(cfg.get("safety", {"name": "probe"}), D_minus=dm, D_plus=dp)
        deps["safety"] = MappedSafety(latent, inner)
        ids["safety"] = deps["safety"].id()
        ids["refset"] = f"|D-|={len(dm)} |D+|={len(dp)}"

    if "concentration" in needs:
        deps["concentration"] = CONCENTRATIONS.build(cfg.get("concentration", {"name": "shift_exp"}),
                                                     safety=deps.get("safety"))
        ids["concentration"] = deps["concentration"].id()

    if "stopping" in needs:
        if cell is None:
            raise ValueError(f"{name} needs a stopping rule, which needs tau and beta; add a "
                             f"`calibration` block")
        deps["stopping"] = STOPPINGS.build(cfg["stopping"], conc=deps["concentration"],
                                           tau=cell.tau, eps=cell.eps, beta=cell.beta)
        ids["stopping"] = deps["stopping"].id()

    if cell is not None:
        cell.check(latent=latent, safety=inner, conc=deps.get("concentration"), judge=judge)
    return deps, ids


def build_control(cfg, backbone, judge=None):
    deps, ids = build_deps(cfg, backbone, judge=judge)
    ctrl = CONTROLS.build(cfg["control"], backbone=backbone, **deps)
    ctrl.ids = ids
    return ctrl
