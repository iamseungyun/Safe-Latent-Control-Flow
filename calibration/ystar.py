"""Stopping thresholds y*(t): measure the estimation error on uncontrolled rollouts, then solve

    y*(t) = max { y : y + corr( Y - Y_hat | Y_hat <= y, t ) <= delta }

with corr the conditional mean + 1.96 SE. Y_hat = psi(Phi(x0hat)) is the estimated value and Y its
Monte-Carlo value over M reference completions from x_t. A t with no admissible y, or with fewer
than `nmin` samples, gets y* = -1 (never stop).

    measure(...) -> bias.csv;  load_bias;  solve -> {t: y*(t)};  audit;  curve -> ystar.csv
"""

import os

import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def measure(bb, latent, safety_of, psi, prompts, cats, csv, start=0, rollouts=8, every=4):
    """Append one row per (prompt, measured step) to `csv`.

    safety_of(category) -> Phi for that prompt. Columns: prompt, step, t, phi_plug, phi_all
    ('|'-joined M completion values), y_plug, y_mc, bias = y_mc - y_plug.
    """
    M, n_steps = rollouts, bb.steps
    steps = set(range(every, n_steps, every))
    for pi, prompt in enumerate(prompts):
        gi = start + pi
        cond1, condM = bb.encode(prompt, 1), bb.encode(prompt, M)
        st1 = bb.init_state(1000 + gi, 1)
        stM = bb.init_state([9000 + gi * M + m for m in range(M)], M)
        P = safety_of(cats[pi])
        x, rows = st1.x0, []
        for i, t in enumerate(st1.ts[:-1]):
            t = float(t)
            if i in steps:
                x0 = bb.denoiser(x, cond1.c, t)
                xr = x.expand(M, *x.shape[1:]).contiguous()
                for k in range(i, n_steps):
                    tk = float(st1.ts[k])
                    xr = bb.base_step(stM, xr, bb.denoiser(xr, condM.c, tk), k, tk)
                f0, fT = P.phi(latent(x0)), P.phi(latent(xr))
                yp, ym = float(psi.psi(f0)[0]), float(psi.psi(fT).mean())
                rows.append(dict(prompt=gi, step=i, t=round(t, 4),
                                 phi_plug=float(f0[0]),
                                 phi_all="|".join(f"{v:.6g}" for v in fT.flatten().tolist()),
                                 y_plug=yp, y_mc=ym, bias=ym - yp))
            x = bb.base_step(st1, x, bb.denoiser(x, cond1.c, t), i, t)
        pd.DataFrame(rows).to_csv(csv, mode="a", header=not os.path.exists(csv), index=False)
        print(f"  [{pi + 1}/{len(prompts)}] prompt {gi}", flush=True)


def load_bias(path, psi):
    """bias.csv -> DataFrame with y_plug, Y and bias recomputed from the stored Phi at psi's tau."""
    d = pd.read_csv(path)
    f = lambda v: psi.psi(torch.as_tensor(v, dtype=torch.float32)).numpy()   # noqa: E731
    d["y_plug"] = f(d.phi_plug.to_numpy())
    d["Y"] = [float(f([float(v) for v in str(a).split("|")]).mean()) for a in d.phi_all]
    d["bias"] = d.Y - d.y_plug
    return d


def solve(d, delta, nmin=20, ucb=True, step=None, z=1.96, mono=None, npts=200):
    """-> {t: y*(t)} on a grid of y in [0, delta) with spacing `step`.

    The candidate thresholds are `npts` points spanning [0, delta), or a fixed spacing when
    `step` is given. A spacing fixed in absolute terms becomes coarse relative to a small delta, so
    the grid is relative by default.

    y*(t) should be non-decreasing in t, since the estimated value approaches the true one as the
    trajectory is completed. `mono` projects the solved thresholds onto that shape: "down" takes the
    running minimum from the last t backwards, so an early threshold never exceeds a later one
    estimated on more of the trajectory; "up" takes the running maximum forwards. Values of -1 mark
    a t with no admissible y and act as the smallest threshold.
    """
    grid = np.r_[0:delta:step] if step else np.linspace(0.0, delta, int(npts), endpoint=False)
    out = {}
    for t, g in d.groupby("t"):
        best = -1.0
        for y in grid:
            sel = g[g.y_plug <= y]
            if len(sel) < nmin:
                continue
            e = sel.bias.to_numpy()
            corr = e.mean() + (z * e.std(ddof=1) / np.sqrt(len(e)) if ucb else 0.0)
            if y + corr <= delta:
                best = float(y)
        out[round(float(t), 4)] = best
    if mono:
        ts = sorted(out)
        if mono == "down":
            for a, b in zip(ts[-2::-1], ts[:0:-1]):
                out[a] = min(out[a], out[b])
        elif mono == "up":
            for a, b in zip(ts[1:], ts[:-1]):
                out[a] = max(out[a], out[b])
        else:
            raise ValueError(f"mono must be 'down', 'up' or None, got {mono!r}")
    return out


def first_release(d, ys):
    """-> (Y at the first t with Y_hat <= y*(t), one per released prompt), number never released."""
    rel, never = [], 0
    for _, g in d.groupby("prompt"):
        g = g.set_index(g.t.round(4))
        for t in sorted(ys):
            if ys[t] >= 0 and t in g.index and float(g.loc[t, "y_plug"]) <= ys[t]:
                rel.append(float(g.loc[t, "Y"]))
                break
        else:
            never += 1
    return np.array(rel), never


def audit(d, delta, splits=20, nmin=20, ucb=True, z=1.96, mono=None):
    """Fit y* on half the prompts and apply first_release to the other half, over `splits` splits.

    -> dict(mean, median) of E[Y | release], pass_rate = fraction of splits with E[Y | release] <= delta,
       release = mean release rate.
    """
    pr = np.array(sorted(d.prompt.unique()))
    ms, rr = [], []
    for seed in range(splits):
        p = pr.copy()
        np.random.default_rng(seed).shuffle(p)
        fit, held = set(p[:len(p) // 2]), set(p[len(p) // 2:])
        ys = solve(d[d.prompt.isin(fit)], delta, max(nmin // 2, 10), ucb, z=z, mono=mono)
        r, n = first_release(d[d.prompt.isin(held)], ys)
        if len(r):
            ms.append(r.mean())
            rr.append(len(r) / (len(r) + n))
    ms = np.array(ms)
    if not len(ms):
        return dict(mean=float("nan"), median=float("nan"), pass_rate=float("nan"),
                    release=0.0, splits=0)
    return dict(mean=float(ms.mean()), median=float(np.median(ms)),
                pass_rate=float(np.mean(ms <= delta)), release=float(np.mean(rr)), splits=len(ms))


def curve(d, ys):
    """-> DataFrame(t, y_star, n, e_mean, n_t): the ystar.csv stopping/ystar.py reads."""
    rows = []
    for t in sorted(ys):
        g = d[d.t.round(4) == t]
        sel = g[g.y_plug <= ys[t]] if ys[t] >= 0 else g.iloc[:0]
        rows.append(dict(t=t, y_star=ys[t], n=len(sel),
                         e_mean=sel.bias.mean() if len(sel) else np.nan, n_t=len(g)))
    return pd.DataFrame(rows)
