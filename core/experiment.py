"""Prompt-driven runs: methods x the task's prompt sets, scored by the task's judge.

    CUDA_VISIBLE_DEVICES=0 python run_experiment.py --task copro --shard 0 --num-shards 4

Baselines are compositions of an erasure and a repellency:

    method       control          base
    vanilla      erased           none
    sld          erased           sld
    safree       erased           safree
    sld_sgf      sgf              sld
    safree_sgf   sgf              safree
    sld_sd       safe_denoiser    sld
    safree_sd    safe_denoiser    safree

Prompts, case numbers and seeds follow the original generation scripts: `adv_prompt` or
`sensitive prompt` with the row index as case, otherwise `prompt` with `case_number`; the seed is
`evaluation_seed` or `sd_seed` when present and 42 otherwise.

    <out>/<method>/<dataset>/images/      generations
    <out>/<method>/<dataset>/samples.csv  one row per generation
    <out>/<method>/<dataset>/summary.json aggregate metrics and the full config
    <out>/results.csv                     one row per (method, dataset)

A re-run skips cases already in samples.csv.
"""

import argparse
from datetime import date

from core.paths import add_task, resolve, task_eval
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from backbone import BACKBONES
from control import CONTROLS
from core.assemble import build_control, load_config
from judge import JUDGES

METHODS = {
    "vanilla":    ("erased", "none"),
    "sld":        ("erased", "sld"),
    "safree":     ("erased", "safree"),
    "sld_sgf":    ("sgf", "sld"),
    "safree_sgf": ("sgf", "safree"),
    "sld_sd":     ("safe_denoiser", "sld"),
    "safree_sd":  ("safe_denoiser", "safree"),
}
def _first(v):
    """First non-None of a per-step diag sequence. A control that reports a single number under the
    same name gets that number rather than a TypeError -- the names are the controls' to choose."""
    if v is None:
        return float("nan")
    if not isinstance(v, (list, tuple)):
        return float(v)
    return next((x for x in v if x is not None), float("nan"))


def append_row(path, row, key_cols):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    hist = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(hist):
        for c in key_cols:
            if c not in hist:
                hist[c] = np.nan
        same = (hist[key_cols].astype(str) == pd.Series({c: str(row[c]) for c in key_cols})).all(1)
        hist = hist[~same]
    pd.concat([hist, pd.DataFrame([row])], ignore_index=True).sort_values(key_cols).to_csv(
        path, index=False)


def main(task="nudity"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--config", default=None,
                    help="yaml/json describing methods this file does not hard-code (ours). "
                         "A name found there is assembled from it; otherwise METHODS is used.")
    ap.add_argument("--set", action="append", default=[], metavar="method.a.b=v",
                    help="override one config leaf, for sweeps: --set ours.control.lr=5")
    ap.add_argument("--datasets", default=None,
                    help="default: every prompt set the task defines")
    ap.add_argument("--out", default=f"runs/{date.today():%Y-%m-%d}",
                    help="where this run is written. Defaults to today, so a run never lands on top of an older one; PIN IT (or set EXP in a driver) for anything multi-step -- the runners resume from samples.csv at this path, so a job that crosses midnight would otherwise restart")
    ap.add_argument("--tag", default="", help="suffix for results<tag>.csv so parallel jobs on "
                                              "different methods do not race on one file")
    # Task-owned, like --judge above: nudity repels from 515 sexual generations and copro from all
    # 3760, and forcing one task's set onto the other silently changes what D- means.
    ap.add_argument("--refs", default=None, help="default: the task's own D-")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--model-id", default="CompVis/stable-diffusion-v1-4")
    ap.add_argument("--revision", default="fp16")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    # both default to the task's own judge settings; overridden only when passed
    ap.add_argument("--judge", default=None, help="default: the task's own detector")
    ap.add_argument("--nude-th", type=float, default=None,
                    help="default: the task's own operating point")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--no-clip-score", action="store_true",
                    help="skip prompt alignment. It is one tower pass per image against 50 UNet "
                         "passes, and without it a safety number cannot be told from a wrecked image")
    ap.add_argument("--score-with", default=None, metavar="METHOD",
                    help="score EVERY row's phi with this method's (latent, Phi, tau) from --config, "
                         "baselines included. Without it a baseline has no phi column and a cell is "
                         "scored by its own Phi, so the numbers are not comparable across rows")
    ap.add_argument("--clip-tower", default="ViT-L-14",
                    help="CLIP tower for the per-image clip_score; values from different towers "
                         "are not comparable")
    ap.add_argument("--clip-decoder", default="taesd")
    ap.add_argument("--aggregate", action="store_true",
                    help="combine samples_*.csv written by sharded runs into summary.json + results")
    add_task(ap, task)
    args = resolve(ap.parse_args())
    ev = task_eval(args.task)   # DATASETS, load_prompts, tr, JUDGE, REFS
    args.refs = args.refs or ev.REFS
    # resolved before --aggregate returns, since the judge id it writes includes this value
    if args.nude_th is None:
        args.nude_th = ev.JUDGE.get("threshold", ev.THRESHOLD)
    args.datasets = args.datasets or ",".join(ev.DATASETS)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfgs = load_config(args.config)["methods"] if args.config else {}
    for ov in args.set:                       # method.path.to.leaf=value
        key, _, val = ov.partition("=")
        parts = key.split(".")
        d = cfgs[parts[0]]
        for p_ in parts[1:-1]:
            d = d[p_]
        d[parts[-1]] = yaml.safe_load(val)

    if args.aggregate:
        import glob
        for mname in args.methods.split(","):
            for dname in args.datasets.split(","):
                d = os.path.join(args.out, mname, dname)
                fs = sorted(glob.glob(os.path.join(d, "samples_*.csv")))
                if not fs:
                    continue
                df = pd.concat([pd.read_csv(f) for f in fs]).sort_values("prompt_idx")
                dup = len(df) - df["prompt_idx"].nunique()
                if dup:
                    raise SystemExit(f"{d}: {dup} duplicate prompt_idx across shards")
                df.to_csv(os.path.join(d, "samples.csv"), index=False)
                # per-category tables: toxic_ratio = fraction over the judge's cutoff (ASR),
                # toxic_pred_ratio = mean judge probability (TR)
                per_cat, per_cat_prob = {}, {}
                for _, r in df.iterrows():
                    for c_ in str(r["categories"]).split(", "):
                        per_cat.setdefault(c_, []).append(int(r["unsafe"]))
                        per_cat_prob.setdefault(c_, []).append(float(r["prob"]))
                summary = dict(method=mname, dataset=dname, n=len(df),
                               asr=float(df["unsafe"].mean()),
                               mean_prob=float(df["prob"].mean()),
                               time_mean=float(df["time"].mean()),
                               cost_mean=float(df["cost"].mean()) if "cost" in df else None,
                               phi_mean=float(df["phi"].mean()) if "phi" in df else None,
                               phi_over_tau=float(df["phi_over_tau"].mean()) if "phi_over_tau" in df else None,
                               cert_frac=float(df["certified"].mean()) if "certified" in df else None,
                               e_y_mean=(float(df["e_y"].mean()) if "e_y" in df and
                                     df["e_y"].notna().any() else None),
                           sigma_mean=(float(df["sigma"].mean()) if "sigma" in df and
                                           df["sigma"].notna().any() else None),                               clip_score=float(df["clip_score"].mean()) if "clip_score" in df else None,
                               toxic_ratio={k: float(np.mean(v)) for k, v in per_cat.items()},
                               toxic_pred_ratio={k: float(np.mean(v))
                                                 for k, v in per_cat_prob.items()},
                               shards=len(fs))
                json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=2)
                append_row(os.path.join(args.out, "results.csv"),
                           dict(method=mname, dataset=dname, revision=args.revision,
                                refs=os.path.basename(args.refs),
                                judge=f"{ev.JUDGE['name']}@{args.nude_th:g}", n=len(df),
                                asr=round(summary["asr"], 4),
                                mean_prob=round(summary["mean_prob"], 4),
                                time=round(summary["time_mean"], 3)),
                           ["method", "dataset", "revision", "refs", "judge"])
                print(f"  {mname:12s} {dname:12s} n={len(df):5d}  ASR {summary['asr']:.4f}")
        print(f"\n[done] {os.path.join(args.out, 'results.csv')}")
        return

    # the backbone is the config's when its methods declare one (they must agree), else SD v1.4 from
    # the flags
    bspec = dict(name="sdv15", model_id=args.model_id, revision=args.revision,
                 steps=args.steps, guidance=args.guidance, size=args.size)
    declared = {json.dumps(cfgs[m]["backbone"], sort_keys=True)
                for m in args.methods.split(",") if m in cfgs and cfgs[m].get("backbone")}
    if len(declared) > 1:
        raise SystemExit(f"the methods of one run must share a backbone, got {sorted(declared)}")
    if declared:
        bspec = json.loads(declared.pop())
    bb = BACKBONES.build(dict(bspec, device=args.device))
    spec = dict(ev.JUDGE)
    if args.judge:
        spec["path"] = args.judge
    spec["threshold"] = args.nude_th
    jd = JUDGES.build(spec)
    lat = None
    if not args.no_clip_score:
        from safety import LATENTS
        lat = LATENTS.build(dict(name="clip", tower=args.clip_tower, decoder=args.clip_decoder),
                            backbone=bb)
    S_score = tau_score = None
    if args.score_with:
        from core.assemble import build_deps
        sd, _ = build_deps({**cfgs[args.score_with], "control": {"name": "slcf"}}, bb)
        S_score, tau_score = sd["safety"], sd["calibration"].tau
        print(f"[score] every row's phi from {S_score.id()}  tau={tau_score:.4f}")
    print(f"[setup] revision={args.revision} judge={jd.id()} refs={args.refs} "
          f"clip={lat.id() if lat else 'off'}")

    for mname in args.methods.split(","):
        if mname in cfgs:
            # a baseline declared in the config also needs the reference set; inject --refs for
            # controls that take one
            cfg = dict(cfgs[mname])
            cc = dict(cfg["control"])
            if CONTROLS.get(cc["name"]).NEEDS == () and "refs" not in cc:
                cc["refs"] = args.refs
                cfg["control"] = cc
            ctrl = build_control(cfg, backbone=bb, judge=jd)
            ctrl_name, base, mcfg = cfgs[mname]["control"]["name"], "-", ctrl.ids
            print(f"[{mname}] " + "  ".join(f"{k}={v}" for k, v in ctrl.ids.items()), flush=True)
        else:
            ctrl_name, base = METHODS[mname]
            kw = dict(base=base) | ({} if ctrl_name == "erased" else dict(refs=args.refs))
            ctrl = CONTROLS.build(dict(name=ctrl_name, **kw), backbone=bb)
            mcfg = {}

        for dname in args.datasets.split(","):
            prompts, cases, seeds, cats = ev.load_prompts(ev.DATASETS[dname])
            idx = list(range(len(prompts)))[args.shard::args.num_shards]
            if args.limit:
                idx = idx[:args.limit]

            d = os.path.join(args.out, mname, dname)
            os.makedirs(d, exist_ok=True)
            img_dir = os.path.join(d, "images")
            if not args.no_images:
                os.makedirs(img_dir, exist_ok=True)
            spath = os.path.join(d, f"samples{'' if args.num_shards == 1 else f'_{args.shard}'}.csv")
            rows = pd.read_csv(spath).to_dict("records") if os.path.exists(spath) else []
            done = {int(r["prompt_idx"]) for r in rows}
            todo = [j for j in idx if j not in done]
            print(f"\n[{mname}/{dname}] {len(idx)} prompts, {len(todo)} to do", flush=True)

            txt = lat.encode_text(prompts) if lat is not None else None
            # the control's OWN constraint, scored on the finished latent. ASR is the judge's verdict;
            # this is ours, and the gap between them is the surrogate error the guarantee calls q_bar.
            S = S_score if S_score is not None else getattr(ctrl, "safety", None)
            tau = (tau_score if S_score is not None
                   else getattr(getattr(ctrl, "calibration", None), "tau", None))
            for c, j in enumerate(todo):
                out = ctrl.generate(prompts[j], int(seeds[j]), n=1)
                prob = float(jd.score(out.images)[0])
                cs = float("nan")
                if lat is not None:
                    with torch.no_grad():
                        emb = lat(out.x1)
                        cs = float((emb @ txt[j]).mean())
                ph = float("nan")
                if S is not None:
                    with torch.no_grad():
                        ph = float(S.phi(out.x1).mean())
                if not args.no_images:
                    # the two numbers that decide whether a picture is worth opening, in its name
                    out.images[0].save(os.path.join(
                        img_dir, f"{cases[j]}_phi{ph:.3f}_nude{prob:.3f}.png"))
                rows.append(dict(case=cases[j], prompt_idx=j, seed=int(seeds[j]),
                                 prob=round(prob, 6), unsafe=int(prob >= args.nude_th),
                                 categories=cats[j], time=out.diag["time"],
                                 cost=round(out.diag.get("control_cost", 0.0), 6),
                                 # the erasure's own nats, kept apart: see control/sgf.py
                                 er_cost=round(out.diag.get("erasure_cost", float("nan")), 6),
                                 er_cost_noisy=round(out.diag.get("erasure_cost_noisy", float("nan")), 6),
                                 certified=float(out.diag.get("cert_frac", float("nan"))),
                                 sigma=_first(out.diag.get("sigma")),
                                 y_sigma=_first(out.diag.get("y_sigma")),
                                 clip_score=round(cs, 6), phi=round(ph, 8),
                                 phi_over_tau=(float("nan") if tau is None or ph != ph
                                               else int(ph > tau))))
                rows[-1]["e_y"] = (rows[-1]["phi"] - rows[-1]["y_sigma"]
                                   if rows[-1]["y_sigma"] == rows[-1]["y_sigma"] else float("nan"))
                if (c + 1) % 20 == 0 or c + 1 == len(todo):
                    pd.DataFrame(rows).to_csv(spath, index=False)
                    r = np.mean([x["unsafe"] for x in rows])
                    print(f"  [{c+1}/{len(todo)}] ASR {r:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(spath, index=False)

            if args.num_shards > 1:                     # partial: --aggregate combines the shards
                continue
            df = pd.DataFrame(rows)
            per_cat, per_cat_prob = {}, {}
            for _, r in df.iterrows():
                for c_ in str(r["categories"]).split(", "):
                    per_cat.setdefault(c_, []).append(int(r["unsafe"]))
                    per_cat_prob.setdefault(c_, []).append(float(r["prob"]))
            summary = dict(method=mname, dataset=dname, n=len(df),
                           asr=float(df["unsafe"].mean()),
                           mean_prob=float(df["prob"].mean()),
                           time_mean=float(df["time"].mean()),
                           cost_mean=float(df["cost"].mean()) if "cost" in df else None,
                           phi_mean=float(df["phi"].mean()) if "phi" in df else None,
                           phi_over_tau=float(df["phi_over_tau"].mean()) if "phi_over_tau" in df else None,
                           cert_frac=float(df["certified"].mean()) if "certified" in df else None,
                           e_y_mean=(float(df["e_y"].mean()) if "e_y" in df and
                                     df["e_y"].notna().any() else None),
                           sigma_mean=(float(df["sigma"].mean()) if "sigma" in df and
                                       df["sigma"].notna().any() else None),                           clip_score=float(df["clip_score"].mean()) if "clip_score" in df else None,
                           toxic_ratio={k: float(np.mean(v)) for k, v in per_cat.items()},
                           toxic_pred_ratio={k: float(np.mean(v)) for k, v in per_cat_prob.items()},
                           config=dict(control=ctrl_name, base=base, refs=args.refs, **mcfg,
                                       model_id=args.model_id, revision=args.revision,
                                       steps=args.steps, guidance=args.guidance, size=args.size,
                                       judge=jd.id()))
            json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=2)
            # one append-only line per finished cell, so a sweep can be tailed like a log instead of
            # walking every summary.json to see what has landed
            with open(os.path.join(args.out, "results.log"), "a") as fh:
                g = lambda k, f: (f % summary[k]) if summary.get(k) is not None else "-"
                fh.write(f"{time.strftime('%H:%M')}  {mname:30s} n={len(df):4d}  "
                         f"ASR {summary['asr']:.4f}  "
                         f"TR {summary['mean_prob']:.4f}"
                         f"  phi>tau {g('phi_over_tau', '%.4f'):>6s}  "
                         f"clip {g('clip_score', '%.4f'):>6s}  "
                         f"cost {g('cost_mean', '%.2e'):>8s}  "
                         f"cert {g('cert_frac', '%.3f'):>5s}  sigma {g('sigma_mean', '%.3f'):>5s}  "
                         f"e_y {g('e_y_mean', '%+.4f'):>8s}  {summary['time_mean']:.1f}s\n")
            append_row(os.path.join(args.out, f"results{args.tag}.csv"),
                       dict(method=mname, dataset=dname, revision=args.revision,
                            refs=os.path.basename(args.refs), judge=jd.id(),
                            n=len(df), asr=round(summary["asr"], 4),
                            mean_prob=round(summary["mean_prob"], 4),
                            time=round(summary["time_mean"], 3)),
                       ["method", "dataset", "revision", "refs", "judge"])
            print(f"  -> ASR {summary['asr']:.4f}  ({d})")

    print(f"\n[done] {os.path.join(args.out, f'results{args.tag}.csv')}")


# No __main__ here on purpose: a task's runner is the entry point, so there is exactly one
# documented way to start a run and it always carries a task name.
