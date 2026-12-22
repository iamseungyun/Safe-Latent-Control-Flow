"""Record of the calibration prompts controlled to the end, from which certify.py lists the candidates of t0.

    python diag_bias_ctrl.py --task copro --config tasks/copro/configs/probe_shiftexp.yaml \
        --method probe_shiftexp_b160 --dataset tasks/copro/data/copro_calib.csv \
        --start 0 --prompts 100 --out runs/copro/cert/record/s0

The same measurement as diag_bias.py, but along the controlled trajectory instead of the uncontrolled
one. Until it stops, SLCF controls every step, so the state at time t of the never-stopped controlled
path is the state the deployed rule decides on at t, whatever the thresholds. Samplers that differ only
in t0 therefore follow this trajectory up to their stop, and one record serves every candidate.

Every --every steps from --min-step, the estimated value Y_hat = psi(Phi(x0hat)) of the rule is
recorded, with Phi of M = --rollouts reference completions from that state. Writes <out>/bias.csv
(columns prompt, step, t, phi_plug, phi_all, y_plug). Prompts already in the file are skipped, so the
run can be sharded with --start/--prompts and resumed.
"""

import argparse
import os
import sys

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from backbone import BACKBONES                                           # noqa: E402
from core.assemble import build_control, load_config                     # noqa: E402
from core.paths import add_task, resolve, task_eval                      # noqa: E402


@torch.no_grad()
def measure(bb, ctrl, prompt, gi, seed, M, every, min_step):
    S = ctrl.safety
    cond1, condM = bb.encode(prompt, 1), bb.encode(prompt, M)
    st1 = bb.init_state(int(seed), 1)
    stM = bb.init_state([9000 + gi * M + m for m in range(M)], M)
    ctrl.begin(prompt, int(seed), 1)
    steps = {i for i in range(every, bb.steps, every) if i >= min_step}
    x, rows = st1.x0, []
    for i, t in enumerate(st1.ts[:-1]):
        t = float(t)
        out = ctrl.plugin(x, t, cond1)
        if i in steps:
            xr = x.expand(M, *x.shape[1:]).contiguous()
            for k in range(i, bb.steps):                               # reference completions
                tk = float(st1.ts[k])
                xr = bb.base_step(stM, xr, bb.denoiser(xr, condM.c, tk), k, tk)
            f0, fT = S.phi(out.x0hat), S.phi(xr)
            rows.append(dict(prompt=gi, step=i, t=round(t, 4), phi_plug=float(f0[0]),
                             phi_all="|".join(f"{v:.6g}" for v in fT.flatten().tolist()),
                             y_plug=float(out.phi_tilde[0])))
        x = ctrl.apply(x, t, out)                                       # controlled to the end
        x = bb.base_step(st1, x, bb.denoiser(x, cond1.c, t), i, t)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True, help="calibration prompt file, or a name in the task's DATASETS")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--prompts", type=int, default=400)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--min-step", type=int, default=16,
                    help="first recorded step (16 = t 0.32; earlier times admit no threshold on any task)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    add_task(ap, "nudity")
    a = resolve(ap.parse_args())
    ev = task_eval(a.task)
    cfg = load_config(a.config)["methods"][a.method]
    bb = BACKBONES.build(dict(cfg.get("backbone") or {"name": "sdv15"}, device=a.device))
    ctrl = build_control(cfg, bb)
    print(f"[bias-ctrl] {a.method}  tau={ctrl.tau:.4f}  M={a.rollouts}", flush=True)
    prompts, _, seeds, _ = ev.load_prompts(ev.DATASETS.get(a.dataset, a.dataset))
    os.makedirs(a.out, exist_ok=True)
    csv = os.path.join(a.out, "bias.csv")
    done = set(pd.read_csv(csv).prompt) if os.path.exists(csv) else set()
    for gi in range(a.start, min(a.start + a.prompts, len(prompts))):
        if gi in done:
            continue
        rows = measure(bb, ctrl, prompts[gi], gi, seeds[gi], a.rollouts, a.every, a.min_step)
        pd.DataFrame(rows).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
        print(f"  prompt {gi}", flush=True)
    print(f"[out] {csv}")


if __name__ == "__main__":
    main()
