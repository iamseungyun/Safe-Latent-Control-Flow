"""SLCF: steer with grad log h at the posterior mean, switch the control off at the stopping time,
then follow the reference dynamics to the end.

    x0hat     = denoiser(x_t)
    grad_logh = -beta * psi'(Phi(x0hat)) * grad Phi(x0hat)

Recorded per sample: the stopping time `sigma`, the value stopped on `y_sigma`, and `control_cost`.
"""

from types import SimpleNamespace

import torch

from .base import CONTROLS, BaseControl


@CONTROLS.register("slcf")
class SLCF(BaseControl):
    NEEDS = ("safety", "stopping", "concentration", "calibration")
    STREAM_NOISE = False
    # a diagnostic may set this to a callable (x, step, t, fresh) to read the released states. The
    # rollout is unchanged: it is called after the rule has fired and before any control is applied.
    on_release = None

    def __init__(self, backbone, lr=1.0, **deps):
        super().__init__(backbone, **deps)
        self.lr = float(lr)
        cell = self.calibration
        self.tau, self.eps, self.beta = cell.tau, cell.eps, cell.beta
        self.delta = self.concentration.delta(self.tau, self.eps)

    def begin(self, prompt, seed, n):
        self.sigma = None
        self.concentration.bind(self.tau)

    @torch.no_grad()
    def plugin(self, x, t, cond, eps=1e-4):
        """x0hat, phi_tilde, h_hat and grad_logh at x_t (psi' by central difference)."""
        x0 = self.bb.denoiser(x, cond.c, float(t))
        p = self.safety.phi(x0)
        pt = self.concentration.psi(p)
        dpsi = (self.concentration.psi(p + eps) - self.concentration.psi(p - eps)) / (2 * eps)
        g = dpsi.view(-1, *([1] * (x0.ndim - 1))) * self.safety.grad_phi(x0)
        return SimpleNamespace(x0hat=x0, phi_tilde=pt, h_hat=torch.exp(-self.beta * pt),
                               grad_logh=-self.beta * g)

    def _cost(self, dx, t, dt):
        """One step of int ||u||^2 / (2 lambda) dt, the running term of

            min_u E[ int ||u||^2/(2 lambda) dt + beta phi_tilde(X_T) ],

        with beta on the terminal term so costs are comparable across beta. See BaseControl.action_cost.
        """
        g2 = self.bb.g2(t) if hasattr(self.bb, "g2") else 1.0
        return dx.flatten(1).pow(2).sum(1) / max(2.0 * g2, 1e-30)

    def apply(self, x, t, out):
        """x_t + lr * u_scale(t) * grad log h, the optimal drift step.

        u_scale(t) equals g2(t) on a fully stochastic sampler.
        """
        us = self.bb.u_scale(t) if hasattr(self.bb, "u_scale") else 1.0
        return x + self.lr * us * out.grad_logh

    @torch.no_grad()
    def rollout(self, st, cond):
        bb, x = self.bb, st.x0
        n = len(x)
        stopped = torch.zeros(n, dtype=torch.bool, device=x.device)
        sigma = torch.full((n,), float("nan"), device=x.device)
        cost = torch.zeros(n, device=x.device)
        y_sig = torch.full((n,), float("nan"), device=x.device)
        trace = []
        for i, t in enumerate(st.ts[:-1]):
            t = float(t)
            tt = bb._tt(t)

            if bool(stopped.all()):                          # coast: reference dynamics
                x = bb.base_step(st, x, bb.denoiser(x, cond.c, t), i, t)
                continue

            out = self.plugin(x, t, cond)                    # pre-control

            if self.stopping.active(i):
                fired, info = self.stopping.should_stop(out, i, t)
                fired = torch.as_tensor(fired, device=x.device).expand(n)
                fresh = fired & ~stopped
                if out.phi_tilde is not None:
                    y_sig = torch.where(fresh, out.phi_tilde, y_sig)   # Y_hat at the release
                sigma = torch.where(fresh, torch.full_like(sigma, t), sigma)
                if self.on_release is not None and bool(fresh.any()):
                    self.on_release(x, i, t, fresh)
                stopped = stopped | fired
                trace.append(info)
                if bool(stopped.all()):                      # every row released at this step
                    x = bb.base_step(st, x, bb.denoiser(x, cond.c, t), i, t)
                    continue
            xn = self.apply(x, t, out)
            # released rows follow the reference from their own sigma on, not the batch's
            keep = (~stopped).view(-1, *([1] * (x.ndim - 1)))
            cost = cost + torch.where(~stopped, self._cost(xn - x, t, st.dt), torch.zeros_like(cost))
            x = torch.where(keep, xn, x)
            x = bb.base_step(st, x, bb.denoiser(x, cond.c, t), i, t)
            self._log(step=i, t=t, tt=int(tt), beta=self.beta,
                      controlling=int((~stopped).sum()), cost=float(cost.mean()))

        self.sigma = sigma
        cert = ~torch.isnan(sigma)
        return x, dict(sigma=[None if bool(torch.isnan(s)) else float(s) for s in sigma],
                       y_sigma=[None if bool(torch.isnan(v)) else float(v) for v in y_sig],
                       certified=cert.tolist(), cert_frac=float(cert.float().mean()),
                       control_cost=float(cost.mean()),
                       stopping=self.stopping.id(), stop_trace=trace)
