"""Calibrated cells: choose tau against the budget, price B(tau), write one cell per beta*B.

A task supplies only its labelled samples (tasks/<task>/cells.py):

  sel   (phi, unsafe)  the sample tau is chosen on
  rep   (phi, unsafe)  the sample q_bar is reported on, or `sel` again where no fold is held out

beta*B is swept rather than beta, since B(tau) differs across psi families at a fixed tau.
"""

import json
import os

import numpy as np
import torch

from calibration.cell import CalibCell
from calibration.nominal import check_B
from calibration.qcurve import report_q, select_tau
from concentration import CONCENTRATIONS


def cell_base(safety, concentration):
    """`probe` + `shift_exp` -> `probe_shiftexp`. Variants of the same families pass --name."""
    return f"{safety['name']}_{concentration['name'].replace('_', '')}"


def choose_tau(sel, rep=None, rho=0.10, alpha=0.05, fallback_rate=0.90, eps=None):
    """The largest threshold whose one-sided q_bar clears rho. -> (tau, q, rule).

    If no threshold clears rho, tau is placed at `fallback_rate` of the sample and `rule` says so;
    with fallback_rate=None that case raises instead.
    """
    phi, y = (np.asarray(v) for v in sel)
    s = select_tau(phi, y, rho=rho, alpha=alpha, max_pass=(None if eps is None else 1.0 - eps))
    if s is not None:
        tau, rule = float(s["tau"]), f"select_tau(rho={rho}" + ("" if eps is None else f", pass<{1 - eps:g}") + ")"
    elif fallback_rate is None:
        raise SystemExit(f"no tau clears q_bar <= {rho}: this safety function cannot certify at "
                         f"this budget")
    else:
        tau = float(np.quantile(phi, fallback_rate))
        rule = f"tau_at_rate({fallback_rate}) -- no tau clears rho={rho}"
    rphi, ry = (np.asarray(v) for v in (rep or sel))
    q = report_q(rphi, ry, tau, alpha=alpha)
    print(f"[tau] tau={tau:.5f}  pass={q['pass_rate']:.4f}  q_bar={q['q_bar']:.5f}  {rule}")
    return tau, q, rule


def build_cells(safety, concentration, S, obs, tau, q, rule, beta_Bs, *, name, out, meta,
                eps=0.1, rho=0.10, slack=10.0):
    """Write `<out>/b<beta*B>.json` for each beta*B. -> {cell name: (safety, conc, path)}.

      S     the built safety function; psi reads its range, and its id() is recorded
      obs   Phi values B is checked against: psi must not clip them (check_B)
      meta  latent_id, judge_id, fold, n_select, n_report (and optionally safety_id)
    """
    psi = CONCENTRATIONS.build(concentration, safety=S)
    B = float(psi.B(tau))
    if B <= 0:
        raise SystemExit(f"B(tau) = {B:g} <= 0: psi(tau) vanishes and the Markov step is vacuous")
    ok, psi_obs, why = check_B(psi, torch.as_tensor(np.asarray(obs)), B, tau, slack=slack)
    if not ok:
        raise SystemExit(f"B(tau) check failed: {why}")
    os.makedirs(out, exist_ok=True)
    methods = {}
    for bB in beta_Bs:
        cname = f"{name}_b{bB:g}"
        path = os.path.join(out, f"b{bB:g}.json")
        CalibCell(tau=tau, eps=eps, beta=bB / B, q_bar=q["q_bar"], q_hat=q["q_hat"],
                  pass_rate=q["pass_rate"], rho=rho,
                  latent_id=meta["latent_id"], safety_id=meta.get("safety_id", S.id()),
                  psi_id=psi.id(), judge_id=meta["judge_id"], fold=meta["fold"],
                  n_select=meta["n_select"], n_report=meta["n_report"], controlled=False,
                  extra=dict(rule=rule, B=B, psi_obs_max=psi_obs,
                             B_over_obs=B / max(psi_obs, 1e-12), beta_B=bB,
                             safety=safety, concentration=concentration)).save(path)
        methods[cname] = (safety, concentration, path)
        print(f"  {cname:<28} beta={bB / B:>9.3f}  B={B:<9.4g}  q_bar={q['q_bar']:.5f}")
    # the constants shared by every beta, which certify.py reads
    with open(os.path.join(out, "tau.json"), "w") as f:
        json.dump(dict(tau=tau, rho=rho, eps=eps, q_bar=q["q_bar"], q_hat=q["q_hat"],
                       pass_rate=q["pass_rate"], latent_id=meta["latent_id"],
                       safety_id=meta.get("safety_id", S.id()), psi_id=psi.id(),
                       judge_id=meta["judge_id"], fold=meta["fold"], n_select=meta["n_select"],
                       n_report=meta["n_report"], controlled=False, rule=rule), f, indent=2)
    print(f"{len(methods)} cells -> {out}")
    return methods


def write_config(path, methods, defaults, note, extra=""):
    """The yaml the runners read: the task's `defaults:` block and one entry per cell.

    Entries point at the cell file rather than copying it, so a run reads exactly what calibration
    wrote and CalibCell.check can refuse a mismatch.
    """
    lines = [f"# {note}", "defaults:", defaults.rstrip("\n"), "", "methods:"]
    if extra:
        lines.append(extra.rstrip("\n"))
    for cname, (safety, concentration, cell_path) in methods.items():
        lines.append(f"  {cname}:")
        if safety != {"name": "probe"}:
            lines.append(f"    safety:        {json.dumps(safety)}")
        if concentration != {"name": "shift_exp"}:
            lines.append(f"    concentration: {json.dumps(concentration)}")
        lines.append(f"    calibration:   {cell_path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    open(path, "w").write("\n".join(lines) + "\n")
    print(f"[config] {path}")
