"""Reject a concentration whose bound B is nominal on the reference data.

Cells store beta = beta*B / B, so a B that psi(Phi) never approaches makes beta too small by that
factor. A cell is refused when B exceeds the observed maximum of psi(Phi) by more than `slack`.
"""

import torch

#: B may exceed the realised maximum by this factor before the cell is called degenerate. Loose on
#: purpose -- clipped families legitimately sit somewhat below their bound.
MAX_SLACK = 5.0


def check_B(psi, phi_ref, B, tau, slack=MAX_SLACK):
    """-> (ok, observed_max, message).

    `phi_ref` is raw Phi on the reporting fold. psi is bound to tau first, the way a run binds it:
    the clipped families read tau inside psi(), so an unbound one raises rather than answering.
    """
    try:
        with torch.no_grad():
            obs = float(torch.as_tensor(psi.bind(tau).psi(torch.as_tensor(phi_ref))).max())
    except (ZeroDivisionError, ValueError, RuntimeError) as e:      # noqa: BLE001
        # B = c_psi * tau for the clipped families, so a tau at the floor of Phi's range makes the
        # temperature zero and psi undefined. Not usable at this tau, which is what to report.
        return False, 0.0, f"psi is undefined at tau={tau:g} (B={B:g}): {e}"
    if obs <= 0:
        return False, obs, f"psi(Phi) <= 0 everywhere on the reference fold (B={B:g})"
    if B > slack * obs:
        return False, obs, (f"B={B:g} is nominal: psi(Phi) never exceeds {obs:.4g} on the reference "
                            f"fold ({B / obs:.0f}x). beta = beta*B/B would be that factor too small "
                            f"and the control would not push.")
    return True, obs, ""
