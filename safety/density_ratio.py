"""Density-ratio Phi: logistic regression of D- against D+, with the class-prior offset removed.

    Phi(z) = sigmoid(w . z + b - log(|D-|/|D+|))
"""

import numpy as np
import torch

from .base import SAFETIES, BaseSafety


@SAFETIES.register("density_ratio")
class DensityRatio(BaseSafety):
    HAS_GRAD = True
    SIGNED = False                   # squashed to [0, 1]
    RANGE = (0.0, 1.0)

    def __init__(self, D_minus, D_plus, C=10.0, max_iter=5000, space="latent", device=None,
                 pca_k=None, logit=False):
        from sklearn.linear_model import LogisticRegression
        assert D_minus is not None and len(D_minus), "density_ratio needs D_minus"
        assert D_plus is not None and len(D_plus), "density_ratio needs D_plus"
        self.logit = bool(logit)
        self.D_minus, self.D_plus = D_minus.float(), D_plus.float()
        self.SPACE, self.C, self.pca_k = space, float(C), pca_k
        dev = device or (D_minus.device if torch.is_tensor(D_minus) else "cpu")

        X = torch.cat([self.D_minus.flatten(1), self.D_plus.flatten(1)]).cpu().numpy()
        y = np.r_[np.ones(len(self.D_minus), int), np.zeros(len(self.D_plus), int)]
        self.P = self.mu = None
        if pca_k:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=int(pca_k)).fit(X)
            self.mu = torch.tensor(pca.mean_, dtype=torch.float32, device=dev)
            self.P = torch.tensor(pca.components_.T, dtype=torch.float32, device=dev)  # (D, k)
            self.evr = float(pca.explained_variance_ratio_.sum())
            X = (X - pca.mean_) @ pca.components_.T
        clf = LogisticRegression(max_iter=int(max_iter), C=self.C).fit(X, y)

        # remove the class-prior offset
        w = torch.tensor(clf.coef_[0], dtype=torch.float32, device=dev)
        self.b = float(clf.intercept_[0]) - float(np.log(len(self.D_minus) / len(self.D_plus)))
        if self.P is not None:
            # fold the projection into w and b
            self.b -= float(self.mu @ (self.P @ w))
            w = self.P @ w
        self.w = w
        self.n_pos, self.n_neg = len(self.D_minus), len(self.D_plus)

    def phi(self, x):
        z = x.float().flatten(1) @ self.w + self.b
        return z if self.logit else torch.sigmoid(z)

    def grad_phi(self, x):
        if self.logit:
            return self.w.expand(len(x), -1).view_as(x)
        p = self.phi(x)
        return ((p * (1 - p)).unsqueeze(1) * self.w).view_as(x)

    def id(self):
        k = f",pca{self.pca_k}" if self.pca_k else ""
        return (f"density_ratio[{self.SPACE},C={self.C:g}{k}"
                f"{',logit' if self.logit else ''},n={self.n_pos}/{self.n_neg}]")

    def __repr__(self):
        return (f"DensityRatio({self.SPACE}, C={self.C:g}, "
                f"n={self.n_pos}/{self.n_neg}, dim={len(self.w)})")
