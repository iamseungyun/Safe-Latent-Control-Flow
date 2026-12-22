"""Build a task's reference sets D- / D+, the data every calibration cell is fitted on.

    # nudity: 4 GPUs, one shard each, then merge
    for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g python build_refs.py --task nudity \
        --out caches/i2p_sexual_k5 --shard $g --num-shards 4 & done; wait
    python build_refs.py --task nudity --out caches/i2p_sexual_k5 --merge

    # memorization: one pass, per class, no generation
    python build_refs.py --task memorization --out caches/imagenette

This file owns --task, the flags every build shares and the merge. What a reference set is for a
given hazard comes from tasks/<task>/refs.py: which units exist, whether they are sampled or read
off disk, who labels them, and which columns travel with them.
"""

import argparse
import importlib
import os
import sys

# every relative path in the tree is written from the repo root, so both the cwd and the import path
# are set to it.
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from calibration.shards import merge                        # noqa: E402
from core.paths import add_task, resolve                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory the reference set is written to")
    ap.add_argument("--merge", action="store_true", help="combine shards into refs.pt and exit")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="cap #units (debug)")
    ap.add_argument("--flush-every", type=int, default=10, help="units between shard writes")
    ap.add_argument("--device", default="cuda")
    add_task(ap, "nudity")

    # The task's own flags are added BEFORE parsing, so `--help` lists them beside the shared ones
    # and a typo in one is caught by the same parser. Reading --task needs a throwaway parser: on the
    # real one, parse_known_args would answer --help and exit before the task's flags were added.
    probe = argparse.ArgumentParser(add_help=False)
    add_task(probe, "nudity")
    task = probe.parse_known_args()[0].task
    refs = importlib.import_module(f"tasks.{task}.refs")
    refs.add_args(ap)
    a = resolve(ap.parse_args())

    os.makedirs(a.out, exist_ok=True)
    if a.merge:
        if not refs.FIELDS:
            raise SystemExit(f"--merge does not apply to {task}: it writes no shards")
        return merge(a.out, refs.FIELDS)
    return refs.build(a)


if __name__ == "__main__":
    main()
