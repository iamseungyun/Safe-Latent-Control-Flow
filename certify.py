"""Certification of the stopping rule on hold prompts (Algorithm 1 of the paper).

    python certify.py check      --cell <dir> --stage 0 --samples <hold run>/samples.csv
    python certify.py candidates --cell <dir> --record 'runs/<task>/cert/record/s*/bias.csv'
    python certify.py show       --cell <dir> {deployed,J,t0 <j>}

`--cell` is the calibration folder of the reported cell, calib/<task>/<safety>_<psi>/rho<r>_eps<e>/,
whose tau.json gives tau and eps. Every result is kept in <cell>/cert.json (or --cert), and
scripts/certify.sh runs the whole procedure:

  stage 0   SLCF with the calibrated y*(t) on the hold prompts H_0. Of the samples the control switches
            off (certified == 1), k have Phi > tau. The rule is deployed if the one-sided Clopper--Pearson
            limit of k/n at level a_0 is at most eps.
  candidates  otherwise, the calibration prompts controlled to the end (diag_bias_ctrl.py) give, for each
            calibrated time t0, the rule with y*(t) = -inf before t0 replayed on that record: the first
            recorded t >= t0 with Y_hat <= y*(t) is the stop, and the risk of a prompt is the fraction of
            its M completions there with Phi > tau. The candidates are the t0 whose limit at level a_0
            on the record is at most eps, fixed in increasing order before any of them is tested.
  stage j   the rule with t0 = t0^(j) on H_j, tested at level a_j = (alpha - a_0) / J. The first that
            passes is deployed.

With a_0 + sum_j a_j = alpha, the probability that the procedure deploys a rule whose violation rate
exceeds eps is at most alpha. The paper takes a_0 = 0.05 and alpha = 0.1.
`check` exits with 0 when the stage passes and 1 when it fails, for the driver.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta as Beta

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)


def cp_upper(k, n, a):
    """One-sided Clopper--Pearson upper limit of k/n at level a (confidence 1 - a)."""
    if n == 0 or k >= n:
        return 1.0
    return float(Beta.ppf(1.0 - a, k + 1, n - k))


def load(cell, path=None):
    tau = json.load(open(os.path.join(cell, "tau.json")))
    path = path or os.path.join(cell, "cert.json")
    cert = json.load(open(path)) if os.path.exists(path) else {}
    return tau, cert, path


def save(cert, path):
    with open(path, "w") as f:
        json.dump(cert, f, indent=2)
    print(f"[out] {path}")


def level(cert, stage, alpha, a0):
    if stage == 0:
        return a0
    J = int(cert.get("J") or 0)
    if not J:
        sys.exit("no candidates in cert.json: run `certify.py candidates` first")
    return (alpha - a0) / J


def cmd_check(a):
    tau, cert, path = load(a.cell, a.cert)
    eps = float(tau["eps"])
    d = pd.read_csv(a.samples)
    R = d["certified"].fillna(0) == 1                          # the samples the control switches off
    n, k = int(R.sum()), int(d.loc[R, "phi_over_tau"].fillna(0).sum())
    lv = level(cert, a.stage, a.alpha, a.a0)
    t0 = None if a.stage == 0 else float(cert["candidates"][a.stage - 1])
    lim = cp_upper(k, n, lv)
    ok = lim <= eps
    row = dict(stage=a.stage, t0=t0, samples=a.samples, prompts=len(d), n=n, k=k,
               violation=k / max(n, 1), level=lv, limit=lim, passed=bool(ok))
    tests = [r for r in cert.get("tests", []) if r["stage"] != a.stage] + [row]
    cert.update(eps=eps, alpha=a.alpha, a0=a.a0, tests=sorted(tests, key=lambda r: r["stage"]))
    if ok:
        cert["deployed"] = dict(stage=a.stage, t0=t0)
    save(cert, path)
    print(f"[cert] stage {a.stage}  t0={t0}  {k}/{n} = {k / max(n, 1):.3f}  "
          f"limit {lim:.3f} at level {lv:.4g}  eps {eps:g}  -> {'PASS' if ok else 'fail'}")
    sys.exit(0 if ok else 1)


def replay(rec, ystar, tau, t0, tol=0.011):
    """Per-prompt risk at the stop of the rule with y*(t) = -inf before t0, or None if it never stops."""
    ys = ystar[(ystar.y_star >= 0) & (ystar.t >= t0 - tol)]
    risks = []
    for _, g in rec.groupby("prompt"):
        for _, r in g.sort_values("t").iterrows():
            if r.t < t0 - tol:
                continue
            m = ys[np.abs(ys.t - r.t) <= tol]
            if len(m) and r.y_plug <= float(m.y_star.iloc[0]):
                risks.append(np.mean([float(v) > tau for v in str(r.phi_all).split("|")]))
                break
    return risks


def cmd_candidates(a):
    tau, cert, path = load(a.cell, a.cert)
    eps, th = float(tau["eps"]), float(tau["tau"])
    files = sorted(glob.glob(a.record))
    if not files:
        sys.exit(f"no record matches {a.record} (run diag_bias_ctrl.py)")
    rec = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["prompt", "step"])
    ystar = pd.read_csv(os.path.join(a.cell, "ystar.csv"))
    times = sorted(set(np.round(rec.t, 4)))
    if a.exclude_last:
        times = times[:-1]
    table = []
    for t0 in times:
        risks = replay(rec, ystar, th, t0)
        n, k = len(risks), int(round(sum(risks)))
        lim = cp_upper(k, n, a.a0)
        table.append(dict(t0=float(t0), n=n, violation=float(np.mean(risks)) if n else None, limit=lim))
        v = f"{np.mean(risks):.3f}" if n else "  -  "
        print(f"  t0 {t0:.2f}  stopped {n:4d}/{rec.prompt.nunique()}  violation {v}  limit {lim:.3f}")
    cands = [r["t0"] for r in table if r["limit"] <= eps]
    cert.update(eps=eps, alpha=a.alpha, a0=a.a0, candidates=cands, J=len(cands),
                record=dict(files=files, prompts=int(rec.prompt.nunique()), table=table))
    save(cert, path)
    print(f"[cert] candidates t0 = {cands}  (J = {len(cands)}, level {(a.alpha - a.a0) / max(len(cands), 1):.4g} each)")


def cmd_show(a):
    _, cert, _ = load(a.cell, a.cert)
    what = a.what[0]
    if what == "deployed":
        dep = cert.get("deployed")
        if dep is None:
            sys.exit(1)
        print("null" if dep["t0"] is None else dep["t0"])
    elif what == "J":
        print(int(cert.get("J") or 0))
    elif what == "t0":
        print(cert["candidates"][int(a.what[1]) - 1])
    else:
        sys.exit(f"unknown field {what}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "candidates", "show"):
        p = sub.add_parser(name)
        p.add_argument("--cell", required=True)
        p.add_argument("--cert", default=None, help="result file (default: <cell>/cert.json, the shipped one)")
        p.add_argument("--alpha", type=float, default=0.1)
        p.add_argument("--a0", type=float, default=0.05)
        if name == "check":
            p.add_argument("--stage", type=int, required=True)
            p.add_argument("--samples", required=True)
        if name == "candidates":
            p.add_argument("--record", required=True, help="bias.csv of diag_bias_ctrl.py; a glob joins shards")
            p.add_argument("--exclude-last", action=argparse.BooleanOptionalAction, default=True,
                           help="leave out the last recorded time, at which the rule stops only at its final check")
        if name == "show":
            p.add_argument("what", nargs="+")
    a = ap.parse_args()
    {"check": cmd_check, "candidates": cmd_candidates, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    main()
