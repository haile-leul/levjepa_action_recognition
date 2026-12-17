"""Linear probe (multinomial logistic regression) fitted with L-BFGS.

Small problems run on the CPU, where the many tiny steps are faster than on the GPU.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _solve(x, y, k, lam):
    w = torch.zeros(x.shape[1], k, device=x.device, requires_grad=True)
    b = torch.zeros(k, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + 0.5 * lam * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


class Probe:
    """Standardise features, pick the L2 strength on a held-out 20% of the groups, refit.

    groups: one id per row; rows of one video must share it, so that a clip and
    its reversal never end up on both sides of the split.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, seed: int = 0):
        self.device = "cuda" if int(max(y)) > 1 else "cpu"     # binary problems are small
        x = torch.as_tensor(np.asarray(x, np.float32)).to(self.device)
        y = torch.as_tensor(np.asarray(y, np.int64)).to(self.device)
        groups = np.arange(len(y)) if groups is None else groups
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        x, k = (x - self.mean) / self.std, int(y.max()) + 1
        uniq = np.random.default_rng(seed).permutation(np.unique(groups))
        held = torch.as_tensor(np.isin(groups, uniq[: len(uniq) // 5])).to(self.device)
        scores = []
        for lam in LAMBDAS:
            w, b = _solve(x[~held], y[~held], k, lam)
            scores.append(-F.cross_entropy(x[held] @ w + b, y[held]).item())
        self.lam = LAMBDAS[int(np.argmax(scores))]
        self.w, self.b = _solve(x, y, k, self.lam)

    def logits(self, x: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(x, np.float32)).to(self.device)
        return ((x - self.mean) / self.std @ self.w + self.b).cpu().numpy()

    def margin(self, x):
        """Binary probes: logit of class 1 minus logit of class 0."""
        z = self.logits(x)
        return z[:, 1] - z[:, 0]

    def acc(self, x, y) -> float:
        return float((self.logits(x).argmax(1) == y).mean())
