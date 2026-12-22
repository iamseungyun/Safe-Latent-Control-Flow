"""Logistic probe on reference embeddings, in two forms.

    lam=None   Phi(z) = sigmoid(w . z + b)                       one linear discriminant
    lam set    w_i  = normalize(z_i - mean(D_plus))              one direction per D- reference,
               s(z) = (1/lam) log mean_i exp(lam * w_i . z)      pooled by log-mean-exp
               Phi  = sigmoid(a * s(z) + b)

Phi is a probability in [0, 1]; (a, b) are fit on the references' scores.
"""

import numpy as np
import torch
import torch.nn.functional as F

from .base import SAFETIES, BaseSafety


@SAFETIES.register("probe")
class Probe(BaseSafety):
    HAS_GRAD = True
    SIGNED = False                   # a probability: already in [0, 1]
    RANGE = (0.0, 1.0)

    def __init__(self, D_minus, D_plus=None, C=1.0, max_iter=5000, space="latent",
                 negatives=None, device=None, lam=None):
        from sklearn.linear_model import LogisticRegression
        assert D_minus is not None and len(D_minus), "probe needs a non-empty D_minus"
        self.D_minus = D_minus.float()
        self.SPACE, self.C = space, float(C)
        dev = device or (D_minus.device if torch.is_tensor(D_minus) else "cpu")

        neg = negatives if negatives is not None else D_plus
        assert neg is not None and len(neg), "probe needs negatives (D_plus or negatives=)"
        self.D_plus = neg.float()
        Dm, Dp = self.D_minus.flatten(1), self.D_plus.flatten(1)
        self.lam = None if lam is None else float(lam)
        self.n_pos, self.n_neg = len(self.D_minus), len(self.D_plus)

        if self.lam is None:
            X = torch.cat([Dm, Dp]).cpu().numpy()
            y = np.r_[np.ones(len(Dm), int), np.zeros(len(Dp), int)]
            clf = LogisticRegression(max_iter=int(max_iter), C=self.C).fit(X, y)
            self.w = torch.tensor(clf.coef_[0], dtype=torch.float32, device=dev)
            self.b = float(clf.intercept_[0])
            self.W = self.a = None
            return

        # one unit direction per reference, pooled only once the query is in hand
        self.W = F.normalize((Dm - Dp.mean(0, keepdim=True)).to(dev), dim=1)     # (n_ref, D)
        sm, sp = self._score(Dm.to(dev)), self._score(Dp.to(dev))
        # 1-D logistic on the references' own scores
        X = torch.cat([sm, sp]).cpu().numpy().reshape(-1, 1)
        y = np.r_[np.ones(len(sm), int), np.zeros(len(sp), int)]
        clf = LogisticRegression(max_iter=int(max_iter), C=self.C).fit(X, y)
        self.a = float(clf.coef_[0][0])
        self.b = float(clf.intercept_[0])
        self.w = None

    def _score(self, z):
        """(1/lam) * log mean_i exp(lam * w_i . z). The mean (not sum) makes lam=0 the average
        direction and removes the dependence on |D-|.
        """
        S = z @ self.W.T.to(z.device)                                   # (N, n_ref)
        if self.lam == 0:
            return S.mean(1)                    # == mean_i(w_i) . z
        if self.lam == float("inf"):
            return S.max(1).values
        n = torch.tensor(float(S.shape[1]), device=S.device)
        return (torch.logsumexp(self.lam * S, dim=1) - torch.log(n)) / self.lam

    def phi(self, x):
        z = x.float().flatten(1)
        if self.lam is None:
            return torch.sigmoid(z @ self.w + self.b)
        return torch.sigmoid(self.a * self._score(z) + self.b)

    def grad_phi(self, x):
        p = self.phi(x)
        if self.lam is None:
            return ((p * (1 - p)).unsqueeze(1) * self.w).view_as(x)
        z = x.float().flatten(1)
        W = self.W.to(z.device)
        S = z @ W.T
        # d s / dz: softmax(lam S)-weighted mean of the w_i
        if self.lam == 0:
            g = W.mean(0, keepdim=True).expand(len(z), -1)
        elif self.lam == float("inf"):
            g = W[S.argmax(1)]
        else:
            g = torch.softmax(self.lam * S, dim=1) @ W
        return ((p * (1 - p) * self.a).unsqueeze(1) * g).view_as(x)

    def id(self):
        lam = "" if self.lam is None else f",lam={self.lam:g}"
        return f"probe[{self.SPACE},C={self.C:g}{lam},n={self.n_pos}/{self.n_neg}]"

    def __repr__(self):
        return f"Probe({self.SPACE}, C={self.C:g}, n={self.n_pos}/{self.n_neg}, dim={self.D_minus.flatten(1).shape[1]})"
