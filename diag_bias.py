"""Measure the estimated and reference-rollout values along uncontrolled trajectories, the input to
ystar_solve.py.

    python diag_bias.py --task nudity --config configs/<cfg>.yaml --method <cell> \
        --dataset tasks/nudity/data/i2p_sexual_calib.csv

For each calibration prompt, every --every steps, M = --rollouts reference completions are run from
the current state. The safety function, concentration and tau are those of the named method.
Writes <out>/bias.csv.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from backbone import BACKBONES                                       # noqa: E402
from calibration import ystar                                        # noqa: E402
from concentration import CONCENTRATIONS                             # noqa: E402
from core.assemble import load_config, load_refset                   # noqa: E402
from core.paths import add_task, resolve, task_eval                  # noqa: E402
from safety import LATENTS, SAFETIES                                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True, help="cell whose curve is measured")
    ap.add_argument("--dataset", required=True, help="calibration prompts: a DATASETS key or csv")
    ap.add_argument("--prompts", type=int, default=400)
    ap.add_argument("--start", type=int, default=0, help="first prompt index (for sharding)")
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--out", default="calib", help="bias.csv goes to <out>/ (resolved to calib/<task>)")
    ap.add_argument("--train", default="tasks/memorization/data/imagenette2-320/train")
    ap.add_argument("--val", default="tasks/memorization/data/imagenette2-320/val")
    ap.add_argument("--device", default="cuda")
    add_task(ap, "nudity")
    a = resolve(ap.parse_args())
    ev = task_eval(a.task)

    cfg = load_config(a.config)["methods"][a.method]
    bb = BACKBONES.build(dict(cfg.get("backbone") or {"name": "sdv15"}, device=a.device))
    latent = LATENTS.build(cfg.get("latent", "raw"), backbone=bb)
    safety = cfg.get("safety", {"name": "probe"})
    tau = float(json.load(open(cfg["calibration"]))["tau"])

    if "refset" in cfg:
        dm, dp = load_refset(cfg["refset"], latent, device=a.device)
        S = SAFETIES.build(safety, D_minus=dm, D_plus=dp)
        safety_of = lambda cat: S                                            # noqa: E731
    else:                                    # memorization: per-class references
        from tasks.memorization.class_refs import ClassRefs
        refs = ClassRefs(a.train, a.val, latent, bb, device=a.device,
                         cache=os.path.join("caches", "memorization",
                                            f"refs_{latent.id().replace('/', '-')}.pt"))
        per_class = {}

        def safety_of(cat):
            w = os.path.basename(os.path.dirname(cat)) if "/" in cat else cat
            if w not in per_class:
                dm, dp = refs.pair(w)
                per_class[w] = SAFETIES.build(safety, D_minus=dm, D_plus=dp)
            return per_class[w]
        S = safety_of(refs.classes()[0])
    psi = CONCENTRATIONS.build(cfg.get("concentration", {"name": "shift_exp"}), safety=S)
    if hasattr(psi, "bind"):
        psi.bind(tau)
    print(f"[bias] {a.method}  tau={tau:.4f}  latent {latent.id()}", flush=True)

    prompts, _, _, cats = ev.load_prompts(ev.DATASETS.get(a.dataset, a.dataset))
    sl = slice(a.start, a.start + a.prompts)
    os.makedirs(a.out, exist_ok=True)
    csv = os.path.join(a.out, "bias.csv")
    if os.path.exists(csv):
        os.remove(csv)
    ystar.measure(bb, latent, safety_of, psi, prompts[sl], cats[sl], csv,
                  start=a.start, rollouts=a.rollouts, every=a.every)
    print(f"[out] {csv}")


if __name__ == "__main__":
    main()
