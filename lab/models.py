"""Lab models: fit(X, y, time) -> predict(X). Ridge, LightGBM (regression or lambdarank by timestamp), and a small MLP
trained on whole timestamps with a choice of loss (mse, huber, ic, listnet, bce)."""
import numpy as np
import torch
from torch import nn


def _std(x, mu, sd):
    """Standardise with TRAIN moments, NaN -> 0, clipped at +-5 sd."""
    return np.clip(np.nan_to_num((x - mu) / sd), -5, 5)


class Ridge:
    def __init__(self, alpha=10.0, **_):
        self.alpha = alpha

    def fit(self, x, y, t, w=None):
        from sklearn.linear_model import Ridge as R
        self.mu, self.sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-12
        self.m = R(alpha=self.alpha).fit(_std(x, self.mu, self.sd), y, sample_weight=w)
        return self

    def predict(self, x):
        return self.m.predict(_std(x, self.mu, self.sd))


class LGBM:
    def __init__(self, objective="regression", n_estimators=300, lr=0.03, leaves=15, min_child=200, **_):
        self.kw = dict(n_estimators=n_estimators, learning_rate=lr, num_leaves=leaves, min_child_samples=min_child,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        self.objective = objective

    def fit(self, x, y, t, w=None):
        import lightgbm as lgb
        if self.objective == "lambdarank":
            order = np.argsort(t, kind="stable")
            x, y, t = x[order], y[order], t[order]
            w = None if w is None else w[order]
            _, counts = np.unique(t, return_counts=True)
            import pandas as pd
            pct = pd.Series(y).groupby(t).rank(pct=True).to_numpy()
            lab = np.clip(np.ceil(pct * 5).astype(int) - 1, 0, 4)               # within-timestamp quintile grade
            self.m = lgb.LGBMRanker(objective="lambdarank", **self.kw).fit(x, lab, group=counts)
        else:
            obj = "binary" if self.objective == "binary" else self.objective
            cls = lgb.LGBMClassifier if obj == "binary" else lgb.LGBMRegressor
            self.m = cls(objective=obj, **self.kw).fit(x, y, sample_weight=w)
        return self

    def predict(self, x):
        if hasattr(self.m, "predict_proba"):
            return self.m.predict_proba(x)[:, 1]
        return self.m.predict(x)


def _groups(t):
    _, inv = np.unique(t, return_inverse=True)
    return inv


def loss_fn(name):
    def per_group(p, y, g, n):
        """Mean over timestamps of a per-timestamp loss (whole timestamps in a batch)."""
        out = []
        for k in torch.unique(g):
            m = g == k
            if m.sum() < 3:
                continue
            pk, yk = p[m], y[m]
            if name == "ic":
                pc, yc = pk - pk.mean(), yk - yk.mean()
                out.append(-(pc * yc).sum() / (pc.norm() * yc.norm() + 1e-8))
            else:                                                       # listnet
                out.append(-(torch.softmax(yk * n, 0) * torch.log_softmax(pk, 0)).sum())
        return torch.stack(out).mean()

    if name == "mse":
        return lambda p, y, g: ((p - y) ** 2).mean()
    if name == "huber":
        return lambda p, y, g: nn.functional.huber_loss(p, y, delta=1.0)
    if name == "bce":
        return lambda p, y, g: nn.functional.binary_cross_entropy_with_logits(p, y)
    if name in ("ic", "listnet"):
        return lambda p, y, g: per_group(p, y, g, 20.0)
    raise ValueError(name)


class MLP:
    def __init__(self, loss="mse", hidden=64, layers=2, dropout=0.1, lr=1e-3, wd=1e-4, epochs=10, bs_times=256,
                 seed=0, device="cpu", **_):
        self.__dict__.update(loss=loss, hidden=hidden, layers=layers, dropout=dropout, lr=lr, wd=wd, epochs=epochs,
                             bs_times=bs_times, seed=seed, device=device)

    def fit(self, x, y, t, w=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.mu, self.sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-8
        xs = _std(x, self.mu, self.sd).astype(np.float32)
        ys = (y / (np.std(y) + 1e-12)).astype(np.float32) if self.loss in ("mse", "huber") else y.astype(np.float32)
        dims = [x.shape[1]] + [self.hidden] * self.layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:], strict=True):
            mods += [nn.Linear(a, b), nn.GELU(), nn.Dropout(self.dropout)]
        self.net = nn.Sequential(*mods, nn.Linear(dims[-1], 1)).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        lf = loss_fn(self.loss)
        g = _groups(t)
        times = np.unique(g)
        X, Y, G = (torch.tensor(a, device=self.device) for a in (xs, ys, g))
        W = None if w is None else torch.tensor(w.astype(np.float32), device=self.device)
        rows_of = [np.flatnonzero(g == k) for k in times]
        self.net.train()
        for _ in range(self.epochs):
            perm = rng.permutation(len(times))
            for a in range(0, len(perm), self.bs_times):
                idx = torch.tensor(np.concatenate([rows_of[k] for k in perm[a:a + self.bs_times]]),
                                   device=self.device)
                p = self.net(X[idx]).squeeze(-1)
                if W is not None and self.loss == "mse":
                    loss = (((p - Y[idx]) ** 2) * W[idx]).mean()               # recency-weighted mse
                else:
                    loss = lf(p, Y[idx], G[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        xs = _std(x, self.mu, self.sd).astype(np.float32)
        return self.net(torch.tensor(xs, device=self.device)).squeeze(-1).cpu().numpy()


class Rule:
    """A model-free baseline: the prediction is sign x one input column (``col`` is its index in the feature list,
    set by run.py from ``name``)."""

    def __init__(self, name="m6", sign=1, **_):
        self.name, self.sign = name, sign

    def fit(self, x, y, t, w=None):
        return self

    def predict(self, x):
        return self.sign * x[:, self.col]


MODELS = {"ridge": Ridge, "lgbm": LGBM, "mlp": MLP, "rule": Rule}
