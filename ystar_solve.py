"""Solve the stopping thresholds y*(t) for one calibration cell and audit the rule.

    python ystar_solve.py --task nudity --bias runs/<exp>/bias/bias.csv --cell calib/nudity/probe_shiftexp/rho0.10_eps0.10/b700.json

Reads the diag_bias.py measurement, recomputes psi at the cell's tau, prints the in-sample and
held-out statistics, and writes ystar.csv next to --bias.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from calibration import ystar                                        # noqa: E402
from concentration import CONCENTRATIONS                             # noqa: E402
from core.paths import add_task, resolve                             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bias", required=True, help="diag_bias.py output")
    ap.add_argument("--cell", required=True, help="calibration cell (tau, eps)")
    ap.add_argument("--concentration", default='{"name": "shift_exp"}', help="psi as JSON")
    ap.add_argument("--nmin", type=int, default=20)
    ap.add_argument("--z", type=float, default=1.96, help="standard errors added to the conditional mean (1.96 = one-sided 95%%)")
    ap.add_argument("--mean", action="store_true", help="correct by the mean instead of mean + 1.96 SE")
    ap.add_argument("--audit", type=int, default=20, help="held-out splits (0 = skip)")
    ap.add_argument("--mono", default=None, choices=("down", "up"),
                    help="project y*(t) onto a non-decreasing shape (see calibration.ystar.solve)")
    ap.add_argument("--out", default=None, help="default: ystar.csv next to --cell")
    add_task(ap, "nudity")
    a = resolve(ap.parse_args())
    ucb = not a.mean

    cell = json.load(open(a.cell))
    psi = CONCENTRATIONS.build(json.loads(a.concentration), safety=None)
    if hasattr(psi, "bind"):
        psi.bind(float(cell["tau"]))
    delta = float(psi.delta(cell["tau"], cell["eps"]))
    d = ystar.load_bias(a.bias, psi)
    print(f"[ystar] tau={cell['tau']:.4f}  delta={delta:.4f}  prompts={d.prompt.nunique()}  "
          f"corr={'mean+' + format(a.z, 'g') + 'SE' if ucb else 'mean'}  nmin={a.nmin}"
          f"{'  mono=' + a.mono if a.mono else ''}")

    ys = ystar.solve(d, delta, a.nmin, ucb, z=a.z, mono=a.mono)
    rel, never = ystar.first_release(d, ys)
    print("y*: " + " ".join(f"{t:.2f}:{v:.3f}" for t, v in sorted(ys.items())))
    print(f"in-sample: released {len(rel)}/{len(rel) + never}, "
          f"E[Y|release]={rel.mean() if len(rel) else float('nan'):.4f}")
    if a.audit:
        r = ystar.audit(d, delta, a.audit, a.nmin, ucb, z=a.z, mono=a.mono)
        print(f"held-out ({r['splits']} splits): E[Y|release] mean {r['mean']:.3f} "
              f"median {r['median']:.3f}  pass {100 * r['pass_rate']:.0f}%  "
              f"release {100 * r['release']:.0f}%")

    out = a.out or os.path.join(os.path.dirname(a.cell), "ystar.csv")
    ystar.curve(d, ys).to_csv(out, index=False)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
