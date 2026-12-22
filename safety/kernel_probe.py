"""Kernel Phi with a closed-form gradient: `kernel_probe`, an RBF-SVM of D- against D+ squashed by a
sigmoid, and `qda`, the sigmoid of a Gaussian log-likelihood ratio.
"""

import numpy as np
import torch

from .base import SAFETIES, BaseSafety


@SAFETIES.register("kernel_probe")
class KernelProbe(BaseSafety):
    RANGE = (0.0, 1.0)
    HAS_GRAD = True
    SIGNED = False

    def __init__(self, D_minus, D_plus, C=1.0, bandwidth=None, topk=5, space="latent", **kw):
        from sklearn.svm import SVC
        self.D_minus, self.D_plus, self.SPACE = D_minus, D_plus, space
        Dm, Dp = D_minus.flatten(1).float(), D_plus.flatten(1).float()
        X = torch.cat([Dm, Dp])
        self.w2 = float(bandwidth) if bandwidth else self._heuristic(Dm, topk)
        y = np.r_[np.ones(len(Dm)), np.zeros(len(Dp))]
        clf = SVC(C=float(C), kernel="rbf", gamma=1.0 / (2.0 * self.w2)).fit(X.cpu().numpy(), y)
        sv = torch.as_tensor(clf.support_vectors_, dtype=torch.float32, device=X.device)
        self.Z = sv
        self.a = torch.as_tensor(clf.dual_coef_[0], dtype=torch.float32, device=X.device)
        self.b = float(clf.intercept_[0])
        self.C, self.n_sv = float(C), len(sv)

    @staticmethod
    def _heuristic(Dm, topk):
        d2 = torch.cdist(Dm, Dm) ** 2
        d2.fill_diagonal_(float("inf"))
        return float(torch.topk(d2, k=min(topk, len(Dm) - 1), dim=1, largest=False)
                     .values.median()) / 2.0

    def _f(self, Z):
        K = torch.exp(-torch.cdist(Z, self.Z.to(Z.device)) ** 2 / (2.0 * self.w2))   # (N, S)
        return K, K @ self.a.to(Z.device) + self.b

    def phi(self, x):
        _, f = self._f(x.flatten(1).float())
        return torch.sigmoid(f)

    def grad_phi(self, x):
        """p(1-p) * sum_i a_i K(z,z_i) * (z_i - z)/w2 -- a pull toward the support vectors."""
        z = x.flatten(1).float()
        K, f = self._f(z)
        p = torch.sigmoid(f)
        aK = K * self.a.to(z.device)                                  # (N, S)
        g = (aK @ self.Z.to(z.device) - aK.sum(1, keepdim=True) * z) / self.w2
        return ((p * (1 - p)).unsqueeze(1) * g).view_as(x)

    def id(self):
        return f"kernel_probe[{self.SPACE},C={self.C:g},sv={self.n_sv}]"


@SAFETIES.register("qda")
class QDA(BaseSafety):
    """One Gaussian per reference set; covariances shrunk toward a scaled identity by `shrink`."""

    RANGE = (0.0, 1.0)
    HAS_GRAD = True
    SIGNED = False

    def __init__(self, D_minus, D_plus, shrink=0.3, space="latent", **kw):
        self.D_minus, self.D_plus, self.SPACE, self.shrink = D_minus, D_plus, space, float(shrink)
        self.mu, self.P, self.logdet = [], [], []
        for D in (D_minus.flatten(1).float(), D_plus.flatten(1).float()):
            m = D.mean(0)
            X = D - m
            S = X.T @ X / max(len(D) - 1, 1)
            S = (1 - self.shrink) * S + self.shrink * torch.eye(
                S.shape[0], device=S.device) * float(S.diagonal().mean())
            self.mu.append(m)
            self.P.append(torch.linalg.inv(S))
            self.logdet.append(float(torch.linalg.slogdet(S)[1]))

    def _f(self, z):
        out = []
        for m, P, ld in zip(self.mu, self.P, self.logdet):
            d = z - m.to(z.device)
            out.append(-0.5 * ((d @ P.to(z.device)) * d).sum(1) - 0.5 * ld)
        return out[0] - out[1]

    def phi(self, x):
        return torch.sigmoid(self._f(x.flatten(1).float()))

    def grad_phi(self, x):
        z = x.flatten(1).float()
        p = torch.sigmoid(self._f(z))
        g = ((z - self.mu[1].to(z.device)) @ self.P[1].to(z.device)
             - (z - self.mu[0].to(z.device)) @ self.P[0].to(z.device))
        return ((p * (1 - p)).unsqueeze(1) * g).view_as(x)

    def id(self):
        return f"qda[{self.SPACE},shrink={self.shrink:g}]"
