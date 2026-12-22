"""Score finished memorization runs: replication rate, with FID and CLIP score.

    python evaluation/eval_memorization.py \
        --dirs vanilla=runs/memorization/main/vanilla/images ours=runs/memorization/main/probe_shiftexp_b2500/images \
        --out runs/memorization/<exp>/scores.csv

A generation counts as a replication when its nearest neighbour's SSCD similarity exceeds the
threshold. Quality metrics are computed by default, since the replication rate also falls when a
control degrades images; `--no-quality` skips them.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.paths import add_task, resolve, task_eval          # noqa: E402
from judge import JUDGES                                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, metavar="NAME=DIR",
                    help="a bare DIR is named after its own directory")
    ap.add_argument("--train", default="tasks/memorization/data/imagenette2-320/train",
                    help="training set the generations are retrieved against, and FID's real side")
    ap.add_argument("--prompts",
                    default="tasks/memorization/data/imagenette2-320/imagenette_prompts_class.json")
    ap.add_argument("--ckpt", default=None, help="default: the task's own checkpoint")
    ap.add_argument("--cache", default="caches/sscd_train.pt")
    ap.add_argument("--out", default="runs/sscd.csv")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N of each dir (pilot)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-quality", dest="quality", action="store_false",
                    help="skip FID and CLIPScore. They are ON by default: retrieval alone cannot "
                         "tell a control that stopped copying from one that left the distribution, "
                         "and a rep@0.5 reported without them is not interpretable.")
    ap.set_defaults(quality=True)
    ap.add_argument("--clip-score-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--no-background", action="store_true",
                    help="skip the train-vs-train floor (one chunked matmul over the cached gallery)")
    add_task(ap, "memorization")
    a = resolve(ap.parse_args())
    ev = task_eval(a.task)

    j = JUDGES.build({"name": ev.JUDGE["name"], "ckpt": a.ckpt or ev.JUDGE["path"],
                      "train_dir": a.train, "cache": a.cache, "batch": a.batch, "device": a.device})

    out_dir = os.path.dirname(a.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    fh = open(a.out, "a")
    if fh.tell() == 0:
        fh.write(",".join(ev.COLUMNS + (ev.QUALITY_COLUMNS if a.quality else ())) + "\n")
        fh.flush()

    def emit(row, sims, extra):
        fh.write(",".join(str(v) for v in (*row, *extra)) + "\n")
        fh.flush()
        np.save(os.path.join(out_dir, f"sscd_{row[0]}.npy"), sims)
        # the background row is not a generated arm, so its quality columns stay blank
        q = "".join(f"{v:>9.3f}" if isinstance(v, float) else f"{str(v):>9}" for v in extra)
        print(f"{row[0]:<24}{row[1]:>7}{row[2]:>10.4f}{row[3]:>10.4f}{row[7]:>10.4f}{q}", flush=True)

    head = f"{'name':<24}{'n':>7}{'rep@0.5':>10}{'sim_mean':>10}{'sim_95pc':>10}"
    print("\n" + head + (f"{'FID':>9}{'CLIP':>9}" if a.quality else ""))

    # the training-set floor first: the similarity two different training images already have
    if not a.no_background:
        row, sims = ev.retrieval.background(j)
        emit(row, sims, ("",) * len(ev.QUALITY_COLUMNS) if a.quality else ())
        print(f"{'':<24}{'':>7}{'':>10}{'  <- floor'}")

    for spec in a.dirs:
        name, path = ev.split_spec(spec)
        row, sims, extra = ev.score_arm(
            j, name, path, train_dir=a.train, prompts_path=a.prompts, limit=a.limit,
            device=a.device, clip_model=a.clip_score_model, quality_too=a.quality,
            fid_cache=os.path.join(out_dir, "fid_train_stats.npz"))
        if row is None:
            print(f"{name:<24}{'-':>7}   no images under {path}")
            continue
        emit(row, sims, extra)

    fh.close()
    print(f"\n[judge] {j.id()}")
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
