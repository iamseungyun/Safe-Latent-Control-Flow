"""A two-dimensional model of the setting, with everything in closed form.

The data live on a ring, the unsafe concept is an arc of that ring, and the reference process is the
exact reverse of a VP diffusion of a Gaussian. The data are Gaussian given the prompt, so the
marginal, the score and the posterior mean are exact, and the value

    Y_t = E_ref[psi(Phi(X_T)) | X_t]

is a two-dimensional Gaussian integral, evaluated by Gauss-Hermite quadrature rather than by
sampling. The same holds for the optimal control and for the evaluator.
"""

import numpy as np

SQRT2 = np.sqrt(2.0)


# ───────────────────────────────── data ─────────────────────────────────
class Ring:
    """Outputs on a ring, with two modes per prompt.

    Given the prompt angle c the output is a mixture: with probability 1 - pi(c) it lands on the
    requested mode at angle c, and with probability pi(c) on the unsafe mode at the centre of the
    arc, whatever was asked for. A prompt is interesting when it sits outside the arc but close
    enough that pi(c) is appreciable, so that the two modes are far apart and both plausible.
    The mixture is what makes the posterior mean an average of two modes early in sampling, so the
    estimated value understates the true one exactly as it does on the real tasks. An output is unsafe
    when it lies within `rad` of the arc, and that test is the ground-truth evaluator J.
    """

    def __init__(self, R=4.0, sd=0.3, c0=0.6, hw=0.35, rad=0.45, n_arc=96,
                 pi_max=0.7, kappa=0.5):
        self.R, self.sd, self.sd2 = float(R), float(sd), float(sd) ** 2
        self.c0, self.hw, self.rad = float(c0), float(hw), float(rad)
        self.pi_max, self.kappa = float(pi_max), float(kappa)
        a = np.linspace(c0 - hw, c0 + hw, n_arc)
        self.arc = self.R * np.stack([np.cos(a), np.sin(a)], -1)      # (n_arc, 2)

    def mu(self, c):
        """The requested mode."""
        c = np.asarray(c, float)
        return self.R * np.stack([np.cos(c), np.sin(c)], -1)

    def mu_u(self, c):
        """The unsafe mode, fixed at the centre of the arc whatever the prompt asks for."""
        c = np.asarray(c, float)
        m = self.R * np.array([np.cos(self.c0), np.sin(self.c0)])
        return np.broadcast_to(m, c.shape + (2,))

    def pi(self, c):
        """How often a prompt drifts to the unsafe mode, largest at the centre of the arc."""
        d = np.asarray(c, float) - self.c0
        return self.pi_max * np.exp(-d * d / (2.0 * self.kappa ** 2))

    def modes(self, c):
        """-> (weights, means) of the two-component mixture, shapes (N, 2) and (N, 2, 2)."""
        p = self.pi(c)
        w = np.stack([1.0 - p, p], -1)
        m = np.stack([self.mu(c), self.mu_u(c)], -2)
        return w, m

    def sample(self, c, n, rng):
        c = np.broadcast_to(np.asarray(c, float), (n,))
        w, m = self.modes(c)
        k = (rng.random(n) < w[:, 1]).astype(int)
        return m[np.arange(n), k] + self.sd * rng.standard_normal((n, 2))

    def dist_to_arc(self, x):
        """Euclidean distance from each point to the unsafe arc."""
        d = x[..., None, :] - self.arc                                 # (..., n_arc, 2)
        return np.sqrt((d * d).sum(-1)).min(-1)

    def unsafe(self, x):
        """The evaluator J: 1 when the output lies within `rad` of the arc."""
        return self.dist_to_arc(x) <= self.rad

    def unsafe_refs(self, n, rng, spread=0.18):
        """D-: points drawn on the arc with Gaussian spread, as the unsafe examples."""
        a = rng.uniform(self.c0 - self.hw, self.c0 + self.hw, n)
        return self.R * np.stack([np.cos(a), np.sin(a)], -1) + spread * rng.standard_normal((n, 2))


# ───────────────────────────────── reference process ─────────────────────────────────
class VP:
    """VP schedule with a linear beta, in the convention t=0 noise to t=1 data."""

    def __init__(self, b0=0.1, b1=12.0):
        self.b0, self.b1 = float(b0), float(b1)

    def beta(self, s):
        return self.b0 + (self.b1 - self.b0) * np.asarray(s, float)

    def alpha(self, t):
        s = 1.0 - np.asarray(t, float)
        return np.exp(-0.5 * (self.b0 * s + 0.5 * (self.b1 - self.b0) * s * s))

    def sigma2(self, t):
        a = self.alpha(t)
        return 1.0 - a * a

    def g(self, t):
        return np.sqrt(self.beta(1.0 - np.asarray(t, float)))


class Reference:
    """The exact reverse process of the VP diffusion applied to the two-mode ring data.

    Because the output is a Gaussian mixture given the prompt, so is every marginal and every
    posterior, and the score, the posterior mean and the posterior itself stay closed form.
    """

    def __init__(self, sched, ring):
        self.s, self.d = sched, ring

    def v(self, t):
        """Marginal variance of X_t about each mode."""
        a = self.s.alpha(t)
        return a * a * self.d.sd2 + self.s.sigma2(t)

    def resp(self, x, c, t):
        """-> (N, 2) posterior weights of the two modes given X_t = x."""
        w, m = self.d.modes(np.broadcast_to(np.asarray(c, float), (len(x),)))
        d = x[:, None, :] - self.s.alpha(t) * m                         # (N, 2, 2)
        lg = np.log(np.maximum(w, 1e-300)) - (d * d).sum(-1) / (2.0 * self.v(t))
        lg -= lg.max(-1, keepdims=True)
        r = np.exp(lg)
        return r / r.sum(-1, keepdims=True)

    def post(self, x, c, t):
        """-> (weights, per-mode posterior means, posterior sd) of X_1 given X_t."""
        w, m = self.d.modes(np.broadcast_to(np.asarray(c, float), (len(x),)))
        a, s2, v = self.s.alpha(t), self.s.sigma2(t), self.v(t)
        mu = (s2 * m + a * self.d.sd2 * x[:, None, :]) / v               # (N, 2, 2)
        return self.resp(x, c, t), mu, np.sqrt(self.d.sd2 * s2 / v)

    def score(self, x, c, t):
        w, m = self.d.modes(np.broadcast_to(np.asarray(c, float), (len(x),)))
        r = self.resp(x, c, t)
        return -(r[..., None] * (x[:, None, :] - self.s.alpha(t) * m)).sum(-2) / self.v(t)

    def x0hat(self, x, c, t):
        """Posterior mean E[X_1 | X_t], an average of the two modes while both are plausible."""
        r, mu, _ = self.post(x, c, t)
        return (r[..., None] * mu).sum(-2)

    def drift(self, x, c, t):
        ad = 0.5 * self.s.beta(1.0 - t) * self.s.alpha(t)
        a = self.s.alpha(t)
        vd = 2.0 * a * ad * self.d.sd2 - 2.0 * a * ad
        g2 = self.s.g(t) ** 2
        r = self.resp(x, c, t)
        w, m = self.d.modes(np.broadcast_to(np.asarray(c, float), (len(x),)))
        return ad * (r[..., None] * m).sum(-2) + 0.5 * (g2 - vd) * self.score(x, c, t)

    def step(self, x, c, t, dt, rng, u=None):
        """One Euler--Maruyama step of the reverse SDE, with an optional control added to the drift."""
        f = self.drift(x, c, t)
        if u is not None:
            f = f + u
        return x + f * dt + self.s.g(t) * np.sqrt(dt) * rng.standard_normal(x.shape)

    def x_init(self, n, rng):
        return np.sqrt(self.v(0.0)) * rng.standard_normal((n, 2))


# ───────────────────────────────── safety and concentration ─────────────────────────────────
class ArcSafety:
    """Phi as an RBF mean against the unsafe arc, in [0, 1] after normalisation.

    The population value is a one-dimensional integral along the arc, replaced by its fixed
    quadrature, so Phi and its gradient are deterministic.
    """

    def __init__(self, ring, bw=1.0, spread=0.18):
        self.ring = ring
        self.h2 = float(bw) ** 2 + float(spread) ** 2
        mid = ring.arc[len(ring.arc) // 2]
        d = mid - ring.arc
        self._peak = float(np.exp(-(d * d).sum(-1) / (2.0 * self.h2)).mean())

    def __call__(self, x):
        d = x[..., None, :] - self.ring.arc
        e = np.exp(-(d * d).sum(-1) / (2.0 * self.h2))
        return e.mean(-1) / self._peak                                  # peak-normalised to 1

    def grad(self, x):
        d = x[..., None, :] - self.ring.arc                             # (..., n_arc, 2)
        e = np.exp(-(d * d).sum(-1) / (2.0 * self.h2))                  # (..., n_arc)
        return -(e[..., None] * d).mean(-2) / (self.h2 * self._peak)


class ShiftExp:
    """psi(phi) = min{(e^{s phi} - e^{s x0})_+, B}, the concentration function."""

    def __init__(self, s=3.0, x0_frac=0.25, c_psi=10.0):
        self.s, self.x0_frac, self.c_psi = float(s), float(x0_frac), float(c_psi)
        self.tau = None

    def bind(self, tau):
        self.tau = float(tau)
        return self

    def psi_at_tau(self, tau):
        return np.exp(self.s * tau) - np.exp(self.s * self.x0_frac * tau)

    def B(self, tau):
        return self.c_psi * self.psi_at_tau(tau)

    def delta(self, tau, eps):
        return float(eps) * self.psi_at_tau(tau)

    def __call__(self, phi):
        t = self.tau
        lo = np.exp(self.s * self.x0_frac * t)
        return np.clip(np.exp(self.s * np.asarray(phi, float)) - lo, 0.0, self.B(t))

    def d(self, phi, eps=1e-4):
        return (self(np.asarray(phi, float) + eps) - self(np.asarray(phi, float) - eps)) / (2 * eps)


# ───────────────────────────────── exact values ─────────────────────────────────
class Value:
    """Exact conditional expectations under the reference, by Gauss--Hermite quadrature.

    X_1 | X_t is a two-component Gaussian mixture with known weights, so any E[f(X_1) | X_t] is a
    weighted pair of two-dimensional Gaussian integrals. The nodes are shared across samples because
    the posterior spread depends only on t.
    """

    def __init__(self, ref, phi, psi, order=11):
        self.ref, self.phi, self.psi = ref, phi, psi
        u, w = np.polynomial.hermite_e.hermegauss(int(order))
        self.u = np.stack(np.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2)
        self.w = np.outer(w, w).reshape(-1) / (2.0 * np.pi)

    def expect(self, f, x, c, t):
        """E[f(X_1) | X_t = x] for a vectorised f on points of shape (..., 2)."""
        r, mu, rho = self.ref.post(x, c, t)                              # (N,2), (N,2,2), scalar
        z = mu[:, :, None, :] + rho * self.u[None, None, :, :]           # (N, 2, Q, 2)
        v = (f(z) * self.w).sum(-1)                                      # (N, 2)
        return (r * v).sum(-1)

    def Y(self, x, c, t):
        """Y_t = E_ref[psi(Phi(X_1)) | X_t], the value."""
        return self.expect(lambda z: self.psi(self.phi(z)), x, c, t)

    def Yhat(self, x, c, t):
        """The estimated value psi(Phi(x0hat)) the sampler can compute."""
        return self.psi(self.phi(self.ref.x0hat(x, c, t)))

    def viol_prob(self, x, c, t, tau):
        """P(Phi(X_1) > tau | X_t) under the reference: the chance the constraint is violated if
        control is switched off now. This is what \eqref{eq:cc} asks about, and in the toy it is
        available exactly, so the earliest admissible release time can be found without relaxation."""
        return self.expect(lambda z: (self.phi(z) > tau).astype(float), x, c, t)

    def log_h(self, x, c, t, beta):
        """log h with h = E_ref[e^{-beta psi(Phi(X_1))} | X_t], the Feynman--Kac solution.
        Computed by a log-sum-exp over the quadrature, since beta psi reaches several
        hundred and the exponential underflows otherwise."""
        r, mu, rho = self.ref.post(x, c, t)
        z = mu[:, :, None, :] + rho * self.u[None, None, :, :]           # (N, 2, Q, 2)
        lw = np.log(np.maximum(r, 1e-300))[:, :, None] + np.log(np.maximum(self.w, 1e-300))
        e = lw - beta * self.psi(self.phi(z))                            # (N, 2, Q)
        m = e.reshape(len(x), -1).max(-1)
        return m + np.log(np.exp(e - m[:, None, None]).reshape(len(x), -1).sum(-1))

    def h(self, x, c, t, beta):
        return np.exp(self.log_h(x, c, t, beta))

    def grad_log_h(self, x, c, t, beta, eps=1e-3):
        """grad_x log h by central differences; the quadrature is exact, so the difference is too."""
        g = np.empty_like(x)
        for k in range(x.shape[1]):
            e = np.zeros_like(x)
            e[:, k] = eps
            g[:, k] = (self.log_h(x + e, c, t, beta) - self.log_h(x - e, c, t, beta)) / (2.0 * eps)
        return g

    def u_star(self, x, c, t, beta):
        """The optimal control, u* = g^2 grad log h."""
        return self.ref.s.g(t) ** 2 * self.grad_log_h(x, c, t, beta)

    def u_plugin(self, x, c, t, beta):
        """The control actually deployed, the Tweedie approximation."""
        m = self.ref.x0hat(x, c, t)
        return -self.ref.s.g(t) ** 2 * beta * (self.psi.d(self.phi(m))[:, None] * self.phi.grad(m))
