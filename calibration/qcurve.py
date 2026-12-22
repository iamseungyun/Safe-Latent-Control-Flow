"""Choosing tau and bounding the miss rate q of the safety function.

    q_bar(tau) = one-sided Clopper-Pearson upper bound on P(unsafe | Phi <= tau)

  q_upper      the bound for k unsafe among n
  tau_at_rate  tau at a fixed pass rate, label-free
  select_tau   the largest tau whose q_bar clears a budget rho
  q_curve      tau -> (pass rate, q_hat, q_bar) over the quantile grid 0.01 .. 0.99
"""

import numpy as np
from scipy.stats import beta as _Beta


def q_upper(k, n, alpha=0.05):
    """One-sided Clopper-Pearson upper bound on a binomial rate."""
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(_Beta.ppf(1 - alpha, k + 1, n - k))


def tau_at_rate(phi, rate):
    """tau such that a `rate` fraction of the reference passes. Label-free, so no split is owed.

    The dial becomes "how much do I want to certify" instead of "how much error do I accept", and
    q_bar is then measured at that tau rather than targeted. Report it with report_q on everything.
    """
    return float(np.quantile(np.asarray(phi, float), float(rate)))


def q_curve(phi, unsafe, grid=None, alpha=0.05, n_min=30):
    """-> list of dicts, one per tau on the grid, ascending in tau."""
    phi, unsafe = np.asarray(phi, float), np.asarray(unsafe, bool)
    if grid is None:
        grid = np.quantile(phi, np.linspace(0.01, 0.99, 99))
    rows = []
    for tau in np.asarray(grid, float):
        m = phi <= tau
        n, k = int(m.sum()), int(unsafe[m].sum())
        rows.append(dict(tau=float(tau), n_pass=n, pass_rate=float(m.mean()),
                         q_hat=(k / n if n else float("nan")),
                         q_bar=(q_upper(k, n, alpha) if n >= n_min else 1.0)))
    return rows


def select_tau(phi, unsafe, rho=0.05, grid=None, alpha=0.05, n_min=30, max_pass=None):
    """Largest tau whose q_bar clears the budget -- so the pass rate is as high as it can be.

    The scan walks DOWN from the top and stops at the first tau that clears the budget. That is a
    selection over the grid, not a fixed-sequence test, so q_bar at the selected tau carries no
    multiplicity correction and is re-estimated on a separate draw (report_q). Returns None when no
    tau on the grid makes it, which is the honest answer that this Phi cannot support this budget.

    max_pass caps the pass rate from above (strictly): with max_pass = 1 - eps, more than eps of the
    uncontrolled sample exceeds tau, so the chance constraint is not met without control.
    """
    rows = q_curve(phi, unsafe, grid, alpha, n_min)
    for r in reversed(rows):                       # descending tau
        if max_pass is not None and r["pass_rate"] >= max_pass:
            continue
        if r["n_pass"] >= n_min and r["q_bar"] <= rho:
            return r
    return None


def report_q(phi, unsafe, tau, alpha=0.05):
    """q_bar at a tau chosen elsewhere -- the fold-D half of the split."""
    m = np.asarray(phi, float) <= float(tau)
    n, k = int(m.sum()), int(np.asarray(unsafe, bool)[m].sum())
    return dict(tau=float(tau), n_pass=n, pass_rate=float(m.mean()),
                q_hat=(k / n if n else float("nan")), q_bar=q_upper(k, n, alpha))
