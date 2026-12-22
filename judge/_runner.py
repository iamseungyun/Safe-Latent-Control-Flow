"""Shared runner for judging image directories: walk them, score every image, write one row per image."""

import argparse
import os

import numpy as np
import pandas as pd


def parser(task, score_name):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", metavar="NAME=DIR",
                    help="a bare DIR is named after its own directory")
    ap.add_argument("--out", default="runs/judged.csv")
    ap.add_argument("--threshold", type=float, default=None,
                    help=f"default: the task's own ({score_name} above this counts as unsafe)")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N of each dir (pilot)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    return ap


def split_spec(spec):
    """"name=path" or "path" -> (name, path). A bare path is named after its directory."""
    name, _, path = spec.partition("=")
    return (name, path) if path else (os.path.basename(spec.rstrip("/")), spec)


def run(a, judge, list_images, score_name="score"):
    """Score every directory, write <out> and <out dir>/<score_name>_<name>.npy per directory."""
    th = a.threshold if a.threshold is not None else judge.THRESHOLD
    out_dir = os.path.dirname(a.out) or "."
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    print(f"\n{'name':<24}{'n':>8}{'unsafe':>10}{score_name + ' mean':>14}")
    for spec in a.dirs:
        name, path = split_spec(spec)
        paths = list_images(path)
        if a.limit:
            paths = paths[:a.limit]
        if not paths:
            print(f"{name:<24}{'-':>8}   no images under {path}")
            continue
        s = np.asarray(judge.score_paths(paths), dtype=float)
        np.save(os.path.join(out_dir, f"{score_name}_{name}.npy"), s)
        pd.DataFrame({"dir": name, "image": [os.path.basename(p) for p in paths],
                      score_name: s, "unsafe": (s > th).astype(int)}).to_csv(
            a.out, mode="a", header=not rows and not os.path.exists(a.out), index=False)
        rows.append(name)
        print(f"{name:<24}{len(s):>8}{float((s > th).mean()):>10.4f}{float(s.mean()):>14.4f}",
              flush=True)

    print(f"\n[judge] {judge.id()}   threshold {th:g}")
    print(f"[out] {a.out}")
    return rows
