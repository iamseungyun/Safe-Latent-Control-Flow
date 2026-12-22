"""Calibration for the toy: the threshold, the margin and the stopping thresholds.

The procedure is the one of the appendix, with one difference: Y_t is exact here, so the thresholds
can be solved both the way the method does it, from M reference completions per state, and exactly,
which is what the toy is for.
"""

from types import SimpleNamespace

import numpy as np
from scipy.stats import beta as _Beta


# ───────────────────────────────── threshold ─────────────────────────────────
def q_upper(k, n, alpha=0.05):
    """One-sided Clopper--Pearson upper bound, \\eqref{eq:qbar}."""
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(_Beta.ppf(1 - alpha, k + 1, n - k))


def select_tau(phi_vals, unsafe, rho=0.10, alpha=0.05, n_min=30):
    """The largest empirical quantile of Phi whose miss rate clears the budget, \\eqref{eq:select-tau}."""
    grid = np.quantile(phi_vals, np.linspace(0.01, 0.99, 99))
    best = None
    for tau in grid:                                     # ascending, keep the last that passes
        m = phi_vals <= tau
        n, k = int(m.sum()), int(unsafe[m].sum())
        if n >= n_min and q_upper(k, n, alpha) <= rho:
            best = SimpleNamespace(tau=float(tau), n_pass=n, pass_rate=float(m.mean()),
                                   q_hat=k / n, q_bar=q_upper(k, n, alpha))
    return best


def calibrate(ring, ref, phi, psi, prompts, rng, tau=0.5, eps=0.1, n=4000, steps=50):
    """Draw uncontrolled outputs and fix tau, psi, delta and B.

    The toy sets the unsafe set directly as {Phi > tau}, so the surrogate is exact and the miss rate
    q is zero by construction. tau is given rather than selected, since with no
    evaluator to disagree with there is nothing to select it against, and the uncontrolled violation
    rate it implies is reported instead.
    """
    x, c = rollout(ref, prompts, n, steps, rng)
    f = phi(x)
    tau = float(tau)
    psi.bind(tau)
    return SimpleNamespace(tau=tau, pass_rate=float((f <= tau).mean()), eps=eps,
                           B=psi.B(tau), delta=psi.delta(tau, eps),
                           base_rate=float((f > tau).mean()), phi=f,
                           beta_of=lambda bB: float(bB) / psi.B(tau))


# ───────────────────────────────── rollouts ─────────────────────────────────
def rollout(ref, prompts, n, steps, rng, control=None, stop=None, record=False):
    """Simulate n outputs. `control(x, c, t)` adds to the drift until `stop` fires per sample.

    -> x (and, when record is set, the release step and the path).
    """
    c = np.asarray(prompts, float)
    c = c if c.size == n else rng.choice(c, n)
    x = ref.x_init(n, rng)
    ts = np.linspace(0.0, 1.0, steps + 1)
    live = np.ones(n, bool)
    sig = np.full(n, np.nan)
    path = [x.copy()] if record else None
    for i in range(steps):
        t, dt = ts[i], ts[i + 1] - ts[i]
        if control is not None and stop is not None:
            fire = live & stop(x, c, t, i)
            sig[fire] = t
            live = live & ~fire
        u = None
        if control is not None and live.any():
            u = np.zeros_like(x)
            u[live] = control(x[live], c[live], t)
        x = ref.step(x, c, t, dt, rng, u)
        if record:
            path.append(x.copy())
    if record:
        return x, c, sig, np.stack(path, 1)
    return (x, c, sig) if control is not None else (x, c)


# ───────────────────────────────── release thresholds ─────────────────────────────────
def bias_table(ref, val, prompts, n, steps, rng, every=4, M=8, exact=False):
    """Plug-in and true values along uncontrolled trajectories, one row per (sample, measured step).

    With `exact` the true value is the quadrature, otherwise the mean of M reference
    completions, which is what the real tasks can do.
    """
    c = rng.choice(np.asarray(prompts, float), n)
    x = ref.x_init(n, rng)
    ts = np.linspace(0.0, 1.0, steps + 1)
    rows = []
    for i in range(steps):
        t, dt = ts[i], ts[i + 1] - ts[i]
        if i % every == 0 and i > 0:
            yh = val.Yhat(x, c, t)
            if exact:
                y = val.Y(x, c, t)
            else:
                y = np.zeros(len(x))
                for _ in range(M):
                    z, _cc = rollout_from(ref, x, c, i, steps, rng)
                    y += val.psi(val.phi(z))
                y /= M
            rows.append(np.stack([np.full(len(x), t), yh, y], 1))
        x = ref.step(x, c, t, dt, rng)
    r = np.concatenate(rows, 0)
    return SimpleNamespace(t=r[:, 0], y_plug=r[:, 1], Y=r[:, 2], bias=r[:, 2] - r[:, 1])


def rollout_from(ref, x, c, i0, steps, rng):
    """Continue the reference dynamics from step i0 to the end."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    z = x.copy()
    for i in range(i0, steps):
        z = ref.step(z, c, ts[i], ts[i + 1] - ts[i], rng)
    return z, c


def solve_ystar(d, delta, npts=200, nmin=20, z=1.96, mono=True, exact=False):
    """y*(t) of \\eqref{eq:ystar}. With `exact` the correction is the conditional mean itself."""
    out = {}
    for t in np.unique(d.t):
        m = d.t == t
        best = -1.0
        for y in np.linspace(0.0, delta, npts, endpoint=False):
            sel = m & (d.y_plug <= y)
            k = int(sel.sum())
            if k < nmin:
                continue
            e = d.bias[sel]
            corr = e.mean() if exact else e.mean() + z * e.std(ddof=1) / np.sqrt(k)
            if y + corr <= delta:
                best = float(y)
        out[round(float(t), 4)] = best
    if mono:
        ts = sorted(out)
        for a, b in zip(ts[-2::-1], ts[:0:-1]):
            out[a] = min(out[a], out[b])
    return out
