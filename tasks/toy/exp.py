"""SLCF on a two-dimensional model where its assumptions hold exactly.

    python tasks/toy/exp.py --out tasks/toy/exp.json

Each prompt asks for a point on a ring and the unsafe concept is an arc of it, so how much control a
sample needs, and when it can stop, depends on the prompt. The evaluator is Phi itself and the
calibration and test prompts come from one distribution, so the assumptions and q = 0
hold by construction.

Everything the real tasks estimate is exact here, so the method is checked against the chance
constraint, P(Phi > tau | R) against eps, and against the oracle stopping time, the same rule
applied to the exact value. The control is the approximate control of the paper,
u = -beta g^2 grad_x Psi(xbar(x, t)).
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                   # noqa: E402

from calibrate import bias_table, calibrate, solve_ystar             # noqa: E402
from core import ArcSafety, Reference, Ring, ShiftExp, VP, Value     # noqa: E402

CFG = dict(R=4.0, sd=0.5, pi_max=0.0, lo=0.35, hi=1.0, tau=0.4)


def make(cfg=CFG):
    ring = Ring(R=cfg["R"], sd=cfg["sd"], pi_max=cfg["pi_max"])
    ref = Reference(VP(), ring)
    phi = ArcSafety(Ring(R=cfg["R"], sd=cfg["sd"], pi_max=cfg["pi_max"]))
    psi = ShiftExp(s=5.0, x0_frac=0.5, c_psi=10.0)
    return ring, ref, phi, psi


def prompts(ring, lo, hi, n=120):
    """Prompt angles on both sides of the arc, from close to it to far from it."""
    d = np.linspace(lo, hi, n // 2)
    return ring.c0 + np.concatenate([d, -d])


def u_approx(val, ref, x, c, t, beta, h=1e-3):
    """u = -beta g^2 grad_x Psi(xbar(x, t)), by central differences through the posterior mean."""
    g = np.empty_like(x)
    for k in range(x.shape[1]):
        e = np.zeros_like(x)
        e[:, k] = h
        g[:, k] = (val.Yhat(x + e, c, t) - val.Yhat(x - e, c, t)) / (2 * h)
    return -ref.s.g(t) ** 2 * beta * g


def simulate(ref, phi, val, cal, c, rng, steps, stop, beta, every=4, record=False, exact=False):
    """Run the controlled sampler. `stop(x, c, t, i)` -> bool per live sample, or None to never stop.

    -> dict with the outputs, the stopping time per sample (1 when never stopped) and the path KL per
    sample. Arms run with the same seed share their noise, so their paths agree until either stops.
    """
    n = len(c)
    x = ref.x_init(n, rng)
    ts = np.linspace(0.0, 1.0, steps + 1)
    live = np.ones(n, bool)
    sig = np.ones(n)
    cost = np.zeros(n)
    path = [x.copy()] if record else None
    for i in range(steps):
        t, dt = ts[i], ts[i + 1] - ts[i]
        if i % every == 0 and i > 0:
            if stop is not None and live.any():
                f = np.zeros(n, bool)
                f[live] = stop(x[live], c[live], t, i)
                sig[f] = t
                live &= ~f
        u = np.zeros_like(x)
        if live.any():
            u[live] = (val.u_star(x[live], c[live], t, beta) if exact
                       else u_approx(val, ref, x[live], c[live], t, beta))
        cost += (u * u).sum(-1) / (2.0 * ref.s.g(t) ** 2) * dt
        x = ref.step(x, c, t, dt, rng, u)
        if record:
            path.append(x.copy())
    out = dict(x=x, sigma=sig, cost=cost, c=c)
    if record:
        out["path"] = np.stack(path, 1)
    return out


def oracle_curve(d, delta, nmin=20):
    """y_o(t) = max{y : mean of Y_t over the calibration samples with Y_t <= y is at most delta}.

    With the exact value there is nothing to correct, and the condition is on the average of the
    released samples, so y_o can exceed delta: the samples below it average less than it."""
    out = {}
    for t in np.unique(d.t):
        y = np.sort(d.Y[d.t == t])
        cm = np.cumsum(y) / np.arange(1, len(y) + 1)
        ok = np.where((cm <= delta) & (np.arange(1, len(y) + 1) >= nmin))[0]
        out[round(float(t), 4)] = float(y[ok[-1]]) if len(ok) else -1.0
    return out


def summarize(r, phi, tau):
    v = phi(r["x"]) > tau
    R = r["sigma"] < 1.0
    return dict(violation=float(v[R].mean()) if R.any() else float("nan"), released=float(R.mean()),
                unsafe=float(v.mean()), sigma=float(r["sigma"].mean()), cost=float(r["cost"].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="test outputs per arm")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eps", default="0.05,0.1")
    ap.add_argument("--beta-B", type=float, default=100.0)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--calib-prompts", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exact", action="store_true",
                    help="also run the optimal control g^2 grad log h, with the optimal and with the SLCF stop")
    ap.add_argument("--out", default="tasks/toy/exp.json")
    a = ap.parse_args()

    ring, ref, phi, psi = make()
    P = prompts(ring, CFG["lo"], CFG["hi"])
    res = dict(cfg=CFG, beta_B=a.beta_B, eps={})
    for eps in [float(e) for e in a.eps.split(",")]:
        rng = np.random.default_rng(a.seed)
        cal = calibrate(ring, ref, phi, psi, P, rng, tau=CFG["tau"], eps=eps, n=4000, steps=a.steps)
        beta = cal.beta_of(a.beta_B)
        val = Value(ref, phi, psi)
        d = bias_table(ref, val, P, a.calib_prompts, a.steps, rng, every=4, M=a.M)
        ys = solve_ystar(d, cal.delta)
        print(f"[eps {eps}] tau {cal.tau}  delta {cal.delta:.4f}  beta {beta:.4f}  "
              f"uncontrolled violation {cal.base_rate:.3f}", flush=True)
        print("  y*/delta " + " ".join(f"{t:.2f}:{v / cal.delta:.2f}" for t, v in sorted(ys.items()) if v >= 0))

        # the oracle curve: the same rule on the exact value, which needs no correction
        de = bias_table(ref, val, P, a.calib_prompts, a.steps, rng, every=4, exact=True)
        yo = oracle_curve(de, cal.delta)
        print("  y_o/delta " + " ".join(f"{t:.2f}:{v / cal.delta:.2f}" for t, v in sorted(yo.items()) if v >= 0))

        def ours(x, c, t, i):
            y = ys.get(round(float(t), 4), -1.0)
            return val.Yhat(x, c, t) <= y if y >= 0 else np.zeros(len(x), bool)

        def oracle(x, c, t, i):
            y = yo.get(round(float(t), 4), -1.0)
            return val.Y(x, c, t) <= y if y >= 0 else np.zeros(len(x), bool)

        c = np.random.default_rng(a.seed + 1).choice(P, a.n)             # same distribution as calibration
        runs = {k: simulate(ref, phi, val, cal, c, np.random.default_rng(a.seed + 2), a.steps, f, beta)
                for k, f in (("ours", ours), ("oracle", oracle))}
        if a.exact:
            for k, f in (("optimal control + optimal stop", oracle),):
                runs[k] = simulate(ref, phi, val, cal, c, np.random.default_rng(a.seed + 2), a.steps, f, beta,
                                   exact=True)

        out = {}
        print(f"  {'arm':<24}{'P(Phi>tau|R)':>14}{'P(R)':>7}{'unsafe':>8}{'sigma':>7}{'cost':>9}")
        for k, r in runs.items():
            s = summarize(r, phi, cal.tau)
            out[k] = s
            print(f"  {k:<24}{s['violation']:>14.4f}{s['released']:>7.3f}{s['unsafe']:>8.4f}"
                  f"{s['sigma']:>7.3f}{s['cost']:>9.3f}", flush=True)
        r = runs["ours"]
        dist = np.abs(((r["c"] - ring.c0) + np.pi) % (2 * np.pi) - np.pi)
        out["per_sample"] = dict(dist=dist.tolist(), sigma=r["sigma"].tolist(),
                                 oracle=runs["oracle"]["sigma"].tolist(), cost=r["cost"].tolist(),
                                 arms={k: v["sigma"].tolist() for k, v in runs.items()})
        out["calib"] = dict(tau=cal.tau, delta=cal.delta, beta=beta, base_rate=cal.base_rate,
                            ystar={str(k): v for k, v in ys.items()}, yoracle={str(k): v for k, v in yo.items()})
        res["eps"][str(eps)] = out
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), default=float)
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
