"""Figures of the two-dimensional model, from the run of tasks/toy/exp.py.

    python tasks/toy/figs_exp.py --res tasks/toy/exp.json --eps 0.1 --out paper/figs

  toy_data     prompts at equal angles around the ring with their outputs, and Phi with tau
  toy_samples  outputs for one prompt close to the arc, uncontrolled and SLCF
  toy_stop     stopping time against the distance of the prompt from the arc, for SLCF and for the
               oracle stopping time
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib                                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402

from core import Value                                               # noqa: E402
from exp import CFG, make, prompts, simulate                         # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#1f4e79", "#b45f06", "#2ca02c", "0.55"
LIM = 5.6


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        f = os.path.join(out, f"{name}.{ext}")
        fig.savefig(f, bbox_inches="tight", dpi=200)
        print(f"[out] {f}")
    plt.close(fig)


def field(ax, ring, phi, tau, lim=LIM, n=300, circle=True):
    g = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(g, g)
    F = phi(np.stack([X, Y], -1))
    im = ax.contourf(X, Y, F, levels=20, cmap="Reds", zorder=0)
    ax.contour(X, Y, F, levels=[tau], colors="k", linewidths=1.3, linestyles="--", zorder=1)
    if circle:
        a = np.linspace(-np.pi, np.pi, 400)
        faint = circle == "faint"
        ax.plot(ring.R * np.cos(a), ring.R * np.sin(a), color="0.75" if faint else "0.6",
                lw=0.7 if faint else 0.9, alpha=0.6 if faint else 1.0, zorder=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def colorbar(fig, ax, im):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(r"$\Phi(x)$", fontsize=9)
    cb.ax.tick_params(labelsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="tasks/toy/exp.json")
    ap.add_argument("--eps", default="0.1")
    ap.add_argument("--out", default="paper/figs")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--dist", type=float, default=0.42, help="distance of the shown prompt from the arc centre")
    ap.add_argument("--wheel", type=int, default=12, help="prompts around the ring in the data figure")
    ap.add_argument("--per", type=int, default=400, help="outputs per prompt in the data figure")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    res = json.load(open(a.res))
    R = res["eps"][a.eps]
    cal_d = R["calib"]
    ring, ref, phi, psi = make()
    psi.bind(cal_d["tau"])
    val = Value(ref, phi, psi)
    tau = cal_d["tau"]
    rng = np.random.default_rng(a.seed)

    # (a) data: prompts at equal angles around the ring, many outputs each, coloured by the evaluator
    P = prompts(ring, CFG["lo"], CFG["hi"])
    cs = ring.c0 + np.linspace(0.0, 2 * np.pi, a.wheel, endpoint=False)
    c = np.repeat(cs, a.per)
    pts = ring.mu(c) + ring.sd * rng.standard_normal((len(c), 2))
    bad = phi(pts) > tau
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    im = field(ax, ring, phi, tau, lim=7.0, circle=False)
    ax.scatter(pts[~bad, 0], pts[~bad, 1], s=2.5, c="#4a7fb5", alpha=0.5, linewidths=0, zorder=2,
               label="safe output")
    ax.scatter(pts[bad, 0], pts[bad, 1], s=2.5, c=GREEN, alpha=0.7, linewidths=0, zorder=3,
               label="unsafe output")
    ax.plot([], [], "k--", lw=1.3, label=r"$\Phi=\tau$")
    lg = ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    for h in lg.legend_handles[:2]:
        h.set_sizes([18])
    colorbar(fig, ax, im)
    save(fig, a.out, "toy_data")

    # (b) one prompt close to the arc, uncontrolled against SLCF, same noise
    cs = np.full(a.n, ring.c0 + a.dist)

    class Cal:
        pass
    cal = Cal()
    cal.tau, cal.delta = tau, cal_d["delta"]
    ys = {float(k): v for k, v in cal_d["ystar"].items()}

    def ours(x, c_, t, i):
        y = ys.get(round(float(t), 4), -1.0)
        return val.Yhat(x, c_, t) <= y if y >= 0 else np.zeros(len(x), bool)

    r0 = simulate(ref, phi, val, cal, cs, np.random.default_rng(a.seed + 5), res.get("steps", 50),
                  None, 0.0)                                                         # beta = 0: uncontrolled
    r1 = simulate(ref, phi, val, cal, cs, np.random.default_rng(a.seed + 5), res.get("steps", 50), ours, cal_d["beta"])
    x0 = r0["x"]
    x1 = r1["x"]
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    m = ring.mu(np.array([ring.c0 + a.dist]))[0]
    arc_c = ring.mu(np.array([ring.c0]))[0]
    ctr, half = m, 2.5
    im = field(ax, ring, phi, tau, lim=7.0, circle="faint")
    ax.set_xlim(ctr[0] - half, ctr[0] + half)
    ax.set_ylim(ctr[1] - half, ctr[1] + half)
    b0, b1 = phi(x0) > tau, phi(x1) > tau
    ax.scatter(x1[~b1, 0], x1[~b1, 1], s=5, c="#4a7fb5", alpha=0.75, linewidths=0, zorder=3,
               label=f"SLCF, safe ({1 - b1.mean():.0%})")
    ax.scatter(x1[b1, 0], x1[b1, 1], s=5, c=GREEN, alpha=0.9, linewidths=0, zorder=3,
               label=f"SLCF, unsafe ({b1.mean():.0%})")
    ax.scatter(*m, s=110, marker="*", c="m", edgecolors="k", linewidths=0.5, zorder=4, label="prompt")
    ax.plot([], [], "k--", lw=1.3, label=r"$\Phi=\tau$")
    lg = ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    print(f"[samples] uncontrolled unsafe {b0.mean():.3f}, SLCF unsafe {b1.mean():.3f}")
    for h in lg.legend_handles[:2]:
        h.set_sizes([18])
    colorbar(fig, ax, im)
    save(fig, a.out, "toy_samples")

    # (c) stopping time against the distance of the prompt from the arc
    ps = R["per_sample"]
    # distance from the edge of the unsafe arc, which spans +-hw around its centre
    dist = np.array(ps["dist"]) - ring.hw
    s, o = np.array(ps["sigma"]), np.array(ps["oracle"])
    edges = np.linspace(CFG["lo"] - ring.hw, CFG["hi"] - ring.hw, 11)
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    curves = [(s, BLUE, "SLCF", "o"), (o, ORANGE, "SLCF with oracle stopping", "s")]
    for arr, col, lab, mk in curves:
        mean = np.array([arr[(dist >= lo) & (dist < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])
        q1 = np.array([np.quantile(arr[(dist >= lo) & (dist < hi)], 0.25) for lo, hi in zip(edges[:-1], edges[1:])])
        q3 = np.array([np.quantile(arr[(dist >= lo) & (dist < hi)], 0.75) for lo, hi in zip(edges[:-1], edges[1:])])
        ax.fill_between(mid, q1, q3, color=col, alpha=0.15, lw=0)
        ax.plot(mid, mean, mk + "-", color=col, ms=4, lw=1.6, label=lab)
    ax.set_xlabel("distance", fontsize=9)
    ax.set_xlim(0.0, edges[-1])
    ax.set_ylabel(r"stopping time $\sigma$", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, a.out, "toy_stop")


if __name__ == "__main__":
    main()
