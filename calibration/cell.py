"""CalibCell: the calibrated constants a run is bound to, and the ids of what produced them.

    tau      threshold of the chance constraint, P(Phi > tau) <= eps
    eps      level of the constraint
    beta     control strength
    q_bar    one-sided Clopper-Pearson upper bound on P(unsafe | Phi <= tau)
    ids      latent, safety function, concentration, judge and fold

A run refuses a cell whose ids do not match its own components.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class CalibCell:
    tau: float
    eps: float
    beta: float
    q_bar: Optional[float] = None          # CP upper on P(unsafe | Phi <= tau), fold D
    q_hat: Optional[float] = None
    pass_rate: Optional[float] = None      # P(Phi <= tau), the fraction a run can certify
    rho: Optional[float] = None            # the q_bar budget tau was selected against
    latent_id: str = ""
    safety_id: str = ""
    psi_id: str = ""
    judge_id: str = ""
    fold: str = ""
    n_select: int = 0                      # fold C size, where tau was chosen
    n_report: int = 0                      # fold D size, where q_bar was measured
    controlled: bool = False               # were tau/q_bar measured on controlled samples?
    extra: dict = field(default_factory=dict)

    @property
    def guarantee(self):
        """q_bar + eps -- the two terms known offline. E_h/(kappa psi(tau)) is added by the run."""
        return None if self.q_bar is None else self.q_bar + self.eps

    def check(self, latent=None, safety=None, conc=None, judge=None):
        """Refuse a component that is not the one tau was calibrated with.

        psi is deliberately NOT enforced. tau comes from the Phi distribution and q_bar from
        P(unsafe | Phi <= tau); neither reads psi. psi enters only kappa, delta and psi(tau), which
        the run computes for itself -- so it stays a free choice, and psi_id records what happened to
        be in use when the cell was written.
        """
        for got, want, what in ((latent, self.latent_id, "latent"), (safety, self.safety_id, "safety"),
                                (judge, self.judge_id, "judge")):
            if got is None or not want:
                continue
            gid = got.id() if hasattr(got, "id") else str(got)
            if gid != want:
                raise ValueError(f"{what} mismatch: calibrated with {want!r}, given {gid!r}")
        return self

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump(asdict(self), open(path, "w"), indent=2)
        return path

    @classmethod
    def load(cls, path):
        return cls(**json.load(open(path)))

    def __repr__(self):
        g = "" if self.guarantee is None else f" guarantee<={self.guarantee:.3f}"
        return (f"CalibCell(tau={self.tau:.4g} eps={self.eps:g} beta={self.beta:g} "
                f"q_bar={self.q_bar} pass={self.pass_rate}{g} "
                f"{'controlled' if self.controlled else 'uncontrolled'})")
