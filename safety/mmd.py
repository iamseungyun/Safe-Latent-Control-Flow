"""Kernel-mean Phi against the unsafe reference set, with K(x, y) = exp(-||x - y||^2 / (2 w2)).

    one-sided   phi(x) = agg_{y in D-} K(x, y)
    witness     phi(x) = agg_{y in D-} K(x, y) - agg_{y in D+} K(x, y)

bandwidth  float | None (median heuristic) | "sgf" | "adaptive";  agg  "mean" | "max" | "softmax".
"""

import torch

from .base import SAFETIES, BaseSafety


@SAFETIES.register("mmd")
class MMD(BaseSafety):
    HAS_GRAD = True

    ADAPTIVE_NEIGHBOURS = (3, 6)     # SGF takes the 4th-6th nearest
    ADAPTIVE_LEVEL = 0.05            # ... and puts K there

    def __init__(self, D_minus, D_plus=None, bandwidth=None, witness=False, space="latent",
                 topk=5, chunk=4096, agg="mean", temp=0.1):
        assert D_minus is not None and len(D_minus), "MMD needs a non-empty D_minus"
        self.D_minus = D_minus.float()
        self.Dm = self.D_minus.flatten(1)
        self.witness = bool(witness) and D_plus is not None
        self.SIGNED = self.witness
        self.SPACE = space
        self.chunk = int(chunk)
        if self.witness:
            self.D_plus = D_plus.float()
            self.Dp = self.D_plus.flatten(1)
        self.agg = str(agg)
        assert self.agg in ("mean", "max", "softmax"), f"unknown agg {agg!r}"
        self.temp = float(temp)
        self.adaptive = bandwidth == "adaptive"
        self.w2 = None if self.adaptive else (
            self._sgf_bandwidth() if bandwidth == "sgf" else
            float(bandwidth) if bandwidth is not None else self._heuristic(topk))

    def _heuristic(self, topk):
        """Median of each reference's k nearest squared distances to the others."""
        d2 = torch.cdist(self.Dm, self.Dm) ** 2
        d2.fill_diagonal_(float("inf"))
        near = torch.topk(d2, k=min(topk, len(self.Dm) - 1), dim=1, largest=False).values
        return float(near.median()) / 2.0

    def _sgf_bandwidth(self):
        """w2 placing the 4th-6th nearest reference at K = ADAPTIVE_LEVEL, computed once on D-."""
        d2 = torch.cdist(self.Dm, self.Dm) ** 2
        d2.fill_diagonal_(float("inf"))
        lo, hi = self.ADAPTIVE_NEIGHBOURS
        r = float(torch.sort(d2, dim=1).values[:, lo:hi].mean())
        import math
        gamma = -math.log(self.ADAPTIVE_LEVEL) / r
        return 1.0 / (2.0 * gamma)

    def _kmean_adaptive(self, X, Y):
        """Per-query bandwidth; the gradient treats gamma as constant."""
        d2 = torch.cdist(X, Y) ** 2
        lo, hi = self.ADAPTIVE_NEIGHBOURS
        r = torch.sort(d2, dim=1).values[:, lo:hi].mean(1, keepdim=True)
        gamma = -torch.log(torch.tensor(self.ADAPTIVE_LEVEL, device=X.device)) / r
        K = torch.exp(-gamma * d2)
        g = -2.0 * gamma * (K.sum(1, keepdim=True) * X - K @ Y)
        return K.mean(1), g / Y.shape[0]

    def _kmean(self, X, Y):
        """agg_y K(x, y) and its gradient, chunked over the reference set."""
        if self.adaptive:
            return self._kmean_adaptive(X, Y)
        if self.agg == "mean":
            acc_k = X.new_zeros(X.shape[0])
            acc_g = torch.zeros_like(X)
            for s in range(0, Y.shape[0], self.chunk):
                Yc = Y[s:s + self.chunk]
                K = torch.exp(-torch.cdist(X, Yc) ** 2 / (2.0 * self.w2))   # (N, m)
                acc_k += K.sum(1)
                acc_g += (K.sum(1, keepdim=True) * X - K @ Yc) / (-self.w2)
            return acc_k / Y.shape[0], acc_g / Y.shape[0]

        if self.agg == "max":
            best = X.new_full((X.shape[0],), -float("inf"))
            arg = X.new_zeros(X.shape[0], X.shape[1])
            for s in range(0, Y.shape[0], self.chunk):
                Yc = Y[s:s + self.chunk]
                K = torch.exp(-torch.cdist(X, Yc) ** 2 / (2.0 * self.w2))
                v, i = K.max(1)
                hit = v > best
                best = torch.where(hit, v, best)
                arg[hit] = Yc[i[hit]]
            # gradient at the arg-max reference
            return best, best.unsqueeze(1) * (X - arg) / (-self.w2)

        # softmax: two passes, shifting by the running max for numerical stability
        T, m = self.temp, X.new_full((X.shape[0],), -float("inf"))
        for s in range(0, Y.shape[0], self.chunk):
            Yc = Y[s:s + self.chunk]
            K = torch.exp(-torch.cdist(X, Yc) ** 2 / (2.0 * self.w2))
            m = torch.maximum(m, K.max(1).values)
        num = X.new_zeros(X.shape[0])
        gnum = torch.zeros_like(X)
        for s in range(0, Y.shape[0], self.chunk):
            Yc = Y[s:s + self.chunk]
            K = torch.exp(-torch.cdist(X, Yc) ** 2 / (2.0 * self.w2))
            w = torch.exp((K - m.unsqueeze(1)) / T)                          # (N, m), <= 1
            num += w.sum(1)
            gnum += (w * K).sum(1, keepdim=True) * X - (w * K) @ Yc
        v = m + T * torch.log(num / Y.shape[0])
        # d/dX of the soft-max is the K-weighted average of the per-reference gradients
        return v, gnum / num.unsqueeze(1) / (-self.w2)

    @torch.no_grad()
    def phi(self, x):
        X = x.float().flatten(1)
        v, _ = self._kmean(X, self.Dm)
        if self.witness:
            v = v - self._kmean(X, self.Dp)[0]
        return v

    @torch.no_grad()
    def grad_phi(self, x):
        X = x.float().flatten(1)
        _, g = self._kmean(X, self.Dm)
        if self.witness:
            g = g - self._kmean(X, self.Dp)[1]
        return g.view_as(x)

    def __repr__(self):
        n = f"{len(self.Dm)}" + (f"/{len(self.Dp)}" if self.witness else "")
        bw = "adaptive" if self.adaptive else f"w2={self.w2:.4g}"
        return f"MMD({'witness' if self.witness else 'one-sided'}, {self.SPACE}, n={n}, {bw})"
