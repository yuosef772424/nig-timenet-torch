"""Round ARCH: the arms. Every net reads (rows, 8 days, 158) scaled inputs and the row's day group and gives one score a
row (or one a row and member). ``base`` is the close mean tower of LONGTRAIN, the only part its score depends on."""
import torch
from torch import nn
from torch.nn import functional as F

BACK, FEATS = 8, 158


def day_mean(x: torch.Tensor, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    return x.new_zeros(len(n), *x.shape[1:]).index_add_(0, g, x) / n.view(-1, *[1] * (x.dim() - 1))


def blocks(x: torch.Tensor, g: torch.Tensor, n: torch.Tensor) -> dict[str, torch.Tensor]:
    """The four blocks of the ``relative`` stem: own, own less the day's mean, that over the day's sd, the mean."""
    mean = day_mean(x, g, n)
    dev = x - mean[g]
    sd = (day_mean(dev * dev, g, n)[g] + 1e-6).sqrt()
    return {"own": x, "dev": dev, "z": dev / sd, "mkt": mean[g]}


def unlean(s: torch.Tensor, u: torch.Tensor, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """The scores (rows, or rows by members) less their day's mean and their day's linear part in ``u``."""
    u = (u - day_mean(u, g, n)[g]).view(-1, *[1] * (s.dim() - 1))
    s = s - day_mean(s, g, n)[g]
    slope = day_mean(s * u, g, n) / (day_mean(u * u, g, n) + 1e-6)
    return s - slope[g] * u


class SkipMlp(nn.Module):
    """Linear(x) + out(mlp(x)), the mlp path zero at the start, then one output."""

    def __init__(self, width_in: int, width: int = 64, depth: int = 2, drop: float = 0.1, in_drop: float = 0.0):
        super().__init__()
        layers, w = [], width_in
        for _ in range(depth):
            layers += [nn.Linear(w, width), nn.GELU(), nn.Dropout(drop)]
            w = width
        self.in_drop, self.mlp = nn.Dropout(in_drop), nn.Sequential(*layers)
        self.linear, self.out, self.fc = nn.Linear(width_in, width), nn.Linear(width, width), nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_drop(x)
        return self.fc(self.linear(x) + self.out(self.mlp(x))).squeeze(-1)


class Flat(nn.Module):
    """The window laid flat. ``use``: the blocks read; ``days``: how many of the last days; ``centre``: the score less
    its mean of the day (the label has none, so the net need not learn it)."""

    def __init__(self, use=("own", "dev", "z", "mkt"), days: int = BACK, centre: bool = False, **kw):
        super().__init__()
        self.use, self.days, self.centre = use, days, centre
        self.net = SkipMlp(len(use) * days * FEATS, **kw)

    def forward(self, b: dict, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        s = self.net(torch.cat([b[k][:, -self.days:] for k in self.use], dim=2).flatten(1))
        return s - day_mean(s, g, n)[g] if self.centre else s


class Token(nn.Module):
    """One encoder shared by the eight days, then attention pooling with the last day as the query (MASTER's reading of
    a coin, without its attention between coins and its gate)."""

    def __init__(self, use=("own", "z"), width: int = 64, drop: float = 0.1):
        super().__init__()
        self.use = use
        self.embed = nn.Linear(len(use) * FEATS, width)
        self.pos = nn.Parameter(torch.zeros(BACK, width))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.att = nn.MultiheadAttention(width, 4, dropout=drop, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width))
        self.query, self.fc = nn.Linear(width, width, bias=False), nn.Linear(width, 1)

    def forward(self, b: dict, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        h = self.embed(torch.cat([b[k] for k in self.use], dim=2)) + self.pos
        a = self.norm1(h)
        h = h + self.att(a, a, a, need_weights=False)[0]
        h = h + self.ffn(self.norm2(h))
        q = self.query(h)
        w = torch.softmax((q * q[:, -1:]).sum(-1) / h.shape[-1] ** 0.5, dim=1)
        return self.fc((w[..., None] * h).sum(1)).squeeze(-1)


class Many(nn.Module):
    """TabM (Gorishniy et al. 2024): ``k`` nets that share their matrices and differ by a sign vector on the inputs and
    small vectors on each layer. Each member has its own loss; the score is their mean."""

    def __init__(self, use=("own", "dev", "z", "mkt"), days: int = BACK, k: int = 16, width: int = 64,
                 drop: float = 0.1, centre: bool = False, novol: bool = False, near: int = 0):
        super().__init__()
        self.use, self.days, self.centre, self.novol = use, days, centre, novol
        d = len(use) * days * FEATS
        self.r = nn.Parameter(torch.randint(0, 2, (k, d)).float() * 2 - 1)
        if near:                                                   # the first ``near`` members see the last day alone
            see = torch.ones(k, days, len(use) * FEATS)
            see[:near, :-1] = 0
            self.register_buffer("see", see.flatten(1))
        self.l1, self.l2 = nn.Linear(d, width), nn.Linear(width, width)
        self.s1, self.s2 = nn.Parameter(torch.ones(k, width)), nn.Parameter(torch.ones(k, width))
        self.fc = nn.Parameter(torch.randn(k, width) / width ** 0.5 / 3)
        self.bias, self.drop = nn.Parameter(torch.zeros(k)), nn.Dropout(drop)

    def forward(self, b: dict, g: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        x = torch.cat([b[k][:, -self.days:] for k in self.use], dim=2).flatten(1)
        # (rows, k, width) = (x * r_k) @ W, computed as x @ (r_k * W): one product, no copy of x a member
        r = self.r * self.see if hasattr(self, "see") else self.r
        w = (r[:, None] * self.l1.weight).flatten(0, 1)
        h = (x @ w.T).unflatten(1, (len(self.r), -1)) + self.l1.bias
        h = self.drop(F.gelu(h * self.s1))
        h = h + self.drop(F.gelu(self.l2(h) * self.s2))
        s = (h * self.fc).sum(-1) + self.bias
        if self.novol:
            return unlean(s, b["vol"], g, n)
        return s - day_mean(s, g, n)[g] if self.centre else s


ARMS = {
    "base": lambda: Flat(),
    "centre": lambda: Flat(use=("own", "z"), centre=True),         # no market block, no level of the day to learn
    "last": lambda: Flat(days=1),                                  # the features already look back 60 days
    "indrop": lambda: Flat(in_drop=0.5),                           # as strong a dropout as MASTER's, on the inputs
    "token": lambda: Token(),
    "many": lambda: Many(days=1),
    # stage 2: the combinations of the three that went on
    "last_centre": lambda: Flat(use=("own", "z"), days=1, centre=True),
    "many_centre": lambda: Many(use=("own", "z"), days=1, centre=True),
    "many_days": lambda: Many(use=("own", "z"), centre=True),
    # Round ARCH2: three cures for the lean against volatility
    "many_lr": lambda: Many(days=1),
    "many_vol": lambda: Many(days=1, novol=True),
    "many_two": lambda: Many(near=8),
}
LR = {"many_lr": 3e-4}                                             # every other arm: 1e-4
