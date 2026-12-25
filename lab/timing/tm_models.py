"""TIMING-L arms. Each: fit(train rows) -> forecasts of the 2, 3 and 6 bar volatility-scaled basket move on the test
rows."""

import lightgbm as lgb
import numpy as np
import torch
from torch import nn

SEEDS, WINDOW, CLIP = 5, 32, 4.0


class Scaler:
    def __init__(self, x: np.ndarray):
        self.mu, self.sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0) + 1e-9

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num((x - self.mu) / self.sd, nan=0.0).clip(-5, 5).astype(np.float32)


def _ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    return np.linalg.solve(x.T @ x + lam * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean()))


def ridge(d: dict, tr: np.ndarray, te: np.ndarray, gap: int) -> np.ndarray:
    """The penalty is chosen inside the training rows: fitted on the first 75 %, read on the rest."""
    s = Scaler(d["x"][tr])
    x, xt, out = s(d["x"][tr]).astype(float), s(d["x"][te]).astype(float), []
    cut = int(len(tr) * 0.75)
    for k in range(d["y"].shape[1]):
        y = d["y"][tr, k].clip(-CLIP, CLIP)
        grid = [0.03, 0.1, 0.3, 1.0, 3.0]
        err = [
            np.mean((y[cut:] - y[:cut].mean() - x[cut:] @ _ridge(x[: cut - gap], y[: cut - gap], lam)) ** 2)
            for lam in grid
        ]
        out.append(xt @ _ridge(x, y, grid[int(np.argmin(err))]) + y.mean())
    return np.stack(out, 1)


def lgbm(d: dict, tr: np.ndarray, te: np.ndarray, gap: int) -> np.ndarray:
    out = np.zeros((len(te), d["y"].shape[1]))
    for k in range(d["y"].shape[1]):
        data = lgb.Dataset(d["x"][tr], d["y"][tr, k].clip(-CLIP, CLIP), free_raw_data=False)
        for seed in range(SEEDS):
            p = {
                "objective": "l2",
                "num_leaves": 7,
                "learning_rate": 0.02,
                "min_data_in_leaf": 300,
                "feature_fraction": 0.3,
                "bagging_fraction": 0.5,
                "bagging_freq": 1,
                "lambda_l2": 10.0,
                "seed": seed,
                "num_threads": 1,
                "verbose": -1,
            }
            out[:, k] += lgb.train(p, data, 200).predict(d["x"][te]) / SEEDS
    return out


class SetNet(nn.Module):
    """One encoder shared by all coins, the mean over the coins, then a head that also sees the market inputs."""

    def __init__(self, n_x: int, n_ch: int, n_y: int, width: int = 48, drop: float = 0.3):
        super().__init__()
        self.coin = nn.Sequential(
            nn.Linear(WINDOW * n_ch, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width), nn.GELU()
        )
        self.head = nn.Sequential(nn.Linear(width + n_x, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, n_y))

    def forward(self, w: torch.Tensor, mask: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        e = (self.coin(w.flatten(2)) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(torch.cat([e, x], 1))


def windows(d: dict, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    idx = d["idx"][rows]
    t = (rows[:, None] + np.arange(-WINDOW + 1, 1)).clip(0)
    w = d["seq"][t[:, None, :], idx.clip(0)[:, :, None]]
    return torch.from_numpy(w), torch.from_numpy((idx >= 0).astype(np.float32))


def setnet(d: dict, tr: np.ndarray, te: np.ndarray, gap: int) -> np.ndarray:
    """Early stopping on the last 15 % of the training rows; the best epoch's weights forecast."""
    torch.set_num_threads(1)
    s = Scaler(d["x"][tr])
    x = torch.from_numpy(s(d["x"]))
    y = torch.from_numpy(d["y"].clip(-CLIP, CLIP).astype(np.float32))
    cut = int(len(tr) * 0.85)
    fit, val, out = tr[: cut - gap], tr[cut:], 0.0

    def predict(net: SetNet, rows: np.ndarray) -> torch.Tensor:
        net.eval()
        with torch.no_grad():
            return torch.cat([net(*windows(d, r), x[r]) for r in np.array_split(rows, max(1, len(rows) // 1024))])

    for seed in range(SEEDS):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = SetNet(x.shape[1], d["seq"].shape[-1], y.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.1)
        best, state, bad = np.inf, None, 0
        for _epoch in range(15):
            net.train()
            for b in np.array_split(rng.permutation(fit), max(1, len(fit) // 256)):
                loss = ((net(*windows(d, b), x[b]) - y[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            v = float(((predict(net, val) - y[val]) ** 2).mean())
            if v < best:
                best, state, bad = v, {k: p.clone() for k, p in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad == 3:
                    break
        net.load_state_dict(state)
        out = out + predict(net, te).numpy() / SEEDS
    return out


ARMS = {"ridge": ridge, "lgb": lgbm, "set": setnet}
