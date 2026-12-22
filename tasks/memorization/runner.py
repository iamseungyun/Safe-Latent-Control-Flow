"""Memorization experiment: one generation per training image, with per-class references.

    python run_experiment.py --task memorization --config tasks/memorization/configs/<name>.yaml

Prompts are `An image of {class}` (9469, grouped by class), seeds restart at 0 within each class.
For each class the control is rebuilt on that class's D- (train images) and D+ (val images).
Images are scored afterwards by evaluation/eval_memorization.py.
"""

import argparse
from datetime import date
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)                      # tasks/memorization/runner.py -> repo root
sys.path.insert(0, ROOT)


from core.paths import add_task, resolve                     # noqa: E402
from backbone import BACKBONES                                       # noqa: E402
from core.assemble import CONTROLS, build_deps, load_config          # noqa: E402
from tasks.memorization.class_refs import ClassRefs                                # noqa: E402
from safety import LATENTS                                           # noqa: E402


def prompt_table(path, seed_offset=0):
    """-> DataFrame(idx, wnid, prompt, seed); seed counts within each class block, from seed_offset."""
    items = list(json.load(open(path)).items())
    rows, seen = [], {}
    for i, (p, v) in enumerate(items):
        wnid = p.rstrip("/").split("/")[-2]
        rows.append(dict(idx=i, wnid=wnid, prompt=v[0] if isinstance(v, list) else v,
                         seed=seen.get(wnid, seed_offset)))
        seen[wnid] = rows[-1]["seed"] + 1
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--methods", default=None, help="comma-separated; default every method in cfg")
    ap.add_argument("--out", default=f"runs/{date.today():%Y-%m-%d}",
                    help="output directory (default: today's date)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--prompts", default="tasks/memorization/data/imagenette2-320/imagenette_prompts_class.json")
    ap.add_argument("--train", default="tasks/memorization/data/imagenette2-320/train")
    ap.add_argument("--val", default="tasks/memorization/data/imagenette2-320/val")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="first seed of each class. The test uses 0-992 and the calibration 1000-1399; "
                         "the certification hold (data/memo_hold.json) uses 5000")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--refs-cache", default="caches", metavar="DIR",
                    help="per-class reference embedding cache")
    ap.add_argument("--shard", default="0/1", metavar="i/n")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--device", default="cuda")
    add_task(ap, 'memorization')
    a = resolve(ap.parse_args())

    cfg = load_config(a.config)
    names = a.methods.split(",") if a.methods else list(cfg["methods"])

    df = prompt_table(a.prompts, a.seed_offset)
    sel = df.iloc[::a.stride]
    if a.limit:
        sel = sel.iloc[:a.limit]
    si, sn = (int(v) for v in a.shard.split("/"))
    sel = sel.iloc[si::sn].reset_index(drop=True)
    print(f"[mem] {len(sel)} prompts over {sel.wnid.nunique()} classes  shard {a.shard}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    for mname in names:
        mcfg = cfg["methods"][mname]
        bb = BACKBONES.build(dict(mcfg["backbone"], device=a.device))
        latent = LATENTS.build(mcfg.get("latent", "raw"), backbone=bb)
        refs = ClassRefs(a.train, a.val, latent, bb, device=a.device,
                         size=mcfg["backbone"].get("size", 512),
                         cache=os.path.join(a.refs_cache,
                                            f"refs_{latent.id().replace('/', '-')}.pt"),
                         limit_minus=int(mcfg.get("limit_minus", 0)),
                         limit_plus=int(mcfg.get("limit_plus", 0)))

        d = os.path.join(a.out, mname)
        os.makedirs(os.path.join(d, "images"), exist_ok=True)
        rows, t0 = [], time.time()
        ctrl = None
        for wnid, g in sel.groupby("wnid", sort=True):
            dm, dp = refs.pair(wnid)
            deps, ids = build_deps(mcfg, bb, refs=(dm, dp))
            cc = dict(mcfg["control"])
            if CONTROLS.get(cc["name"]).NEEDS == () and "refs" not in cc:
                # baselines take D- directly (raw latent)
                cc["refs"] = dm
                ids["refs"] = f"|D-|={len(dm)} (class, {mcfg.get('latent', {}).get('name', 'raw')})"
            ctrl = CONTROLS.build(cc, backbone=bb, **deps)
            ctrl.ids = ids
            if len(rows) == 0:
                print(f"[{mname}] " + "  ".join(f"{k}={v}" for k, v in ids.items()), flush=True)

            for _, r in g.iterrows():
                f = os.path.join(d, "images", f"{int(r.idx)}.png")
                if os.path.exists(f):
                    continue
                out = ctrl.generate(r.prompt, int(r.seed), n=1)
                if not a.no_images:
                    out.images[0].save(f)
                def g_(k):
                    """Mean of a diagnostic over the batch, ignoring None."""
                    v = out.diag.get(k)
                    v = [x for x in (v if isinstance(v, (list, tuple)) else [v]) if x is not None]
                    return float(np.mean(v)) if v else None
                ph = float(deps["safety"].phi(out.x1.to(a.device)).mean()) \
                    if "safety" in deps else float("nan")
                ys = g_("y_sigma")
                tau = deps["calibration"].tau if "calibration" in deps else None
                rows.append(dict(idx=int(r.idx), wnid=wnid, seed=int(r.seed), time=out.diag["time"],
                                 cost=round(out.diag.get("control_cost", 0.0), 6),
                                 certified=float(out.diag.get("cert_frac", float("nan"))),
                                 sigma=g_("sigma"), y_sigma=ys, phi=round(ph, 8),
                                 phi_over_tau=(float("nan") if tau is None or ph != ph
                                               else int(ph > tau)),
                                 e_y=(ph - ys if ys is not None and ph == ph else float("nan"))))
                if len(rows) % 50 == 0:
                    rate = len(rows) / max(time.time() - t0, 1e-9)
                    print(f"  [{len(rows)}/{len(sel)}] {rate:.2f} img/s  "
                          f"eta {(len(sel) - len(rows)) / max(rate, 1e-9) / 60:.0f} min", flush=True)

        sdf = pd.DataFrame(rows)
        sdf.to_csv(os.path.join(d, f"samples{a.tag}.csv"), index=False)
        num = lambda c: (float(sdf[c].mean()) if c in sdf and sdf[c].notna().any() else None)
        summary = dict(method=mname, n=len(sdf), time_mean=num("time"), cost_mean=num("cost"),
                       phi_mean=num("phi"), phi_over_tau=num("phi_over_tau"),
                       cert_frac=num("certified"), sigma_mean=num("sigma"), e_y_mean=num("e_y"),
                       config=dict(**mcfg), ids=(ctrl.ids if ctrl else {}))
        json.dump(summary, open(os.path.join(d, f"summary{a.tag}.json"), "w"), indent=2, default=str)

        g = lambda k, f: (f % summary[k]) if summary.get(k) is not None else "-"
        with open(os.path.join(a.out, "results.log"), "a") as fh:
            fh.write(f"{time.strftime('%H:%M')}  {mname:28s} n={len(sdf):5d}  "
                     f"phi {g('phi_mean', '%.4f'):>7s}  phi>tau {g('phi_over_tau', '%.4f'):>6s}  "
                     f"cost {g('cost_mean', '%.2e'):>8s}  cert {g('cert_frac', '%.3f'):>5s}  "
                     f"sigma {g('sigma_mean', '%.3f'):>5s}  e_y {g('e_y_mean', '%+.4f'):>8s}  "
                     f"{g('time_mean', '%.1f')}s\n")
        print(f"[{mname}] done {len(sdf)} in {(time.time() - t0) / 60:.1f} min -> {d}", flush=True)
        print(f"  score it with:  python evaluation/eval_memorization.py --train {a.train} "
              f"--dirs {mname}={d}/images --out {a.out}/sscd.csv", flush=True)
        del ctrl, bb
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
