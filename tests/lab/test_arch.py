"""Round ARCH (lab/arch): the arms and the loss of the fast trainer agree with the parts they stand for."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

LAB = Path(__file__).parents[2] / "lab"
sys.path[:0] = [str(LAB / "arch"), str(LAB / "xs")]
import arch_nets as N  # noqa: E402
import arch_paper as Q  # noqa: E402
import arch_train as T  # noqa: E402
import xs_loss  # noqa: E402


def _rows(seed: int = 0):
    torch.manual_seed(seed)
    g = torch.repeat_interleave(torch.arange(3), torch.tensor([9, 14, 11]))
    return torch.randn(len(g), N.BACK, N.FEATS), g, torch.bincount(g).float()


def test_blocks_are_those_of_the_relative_stem():
    from nig_timenet_torch.model.cross_coin import RelativeInputs
    x, g, n = _rows()
    b = N.blocks(x, g, n)
    want = RelativeInputs()(x, g)
    assert torch.allclose(torch.cat([b[k] for k in ("own", "dev", "z", "mkt")], dim=2), want, atol=1e-5)


@pytest.mark.parametrize("arm", list(N.ARMS))
def test_every_arm_scores_a_coin_without_looking_at_the_order_of_rows(arm):
    x, g, n = _rows()
    net = N.ARMS[arm]().eval()
    with torch.no_grad():
        vol, order = torch.rand(len(g)), torch.randperm(len(g))
        p = net(N.blocks(x, g, n) | {"vol": vol}, g, n)
        q = net(N.blocks(x[order], g[order], n) | {"vol": vol[order]}, g[order], n)
    assert p.shape[0] == len(g)
    assert torch.allclose(p[order], q, atol=1e-5)


def test_the_loss_of_members_is_the_mean_of_their_losses():
    x, g, n = _rows()
    p, y = torch.randn(len(g), 4), torch.randn(len(g))
    each = torch.stack([xs_loss.day_mse(p[:, k], y, g) for k in range(4)]).mean()
    assert torch.allclose(T.loss_of(p, y, g), each, atol=1e-6)


def test_batches_hold_whole_days_once():
    size = np.array([300, 500, 400, 700, 100])
    got = T.day_batches(np.arange(5), size, np.random.default_rng(0))
    assert sorted(sum(got, [])) == list(range(5))
    assert all(sum(size[d] for d in b) <= 1024 for b in got)


def test_many_is_each_member_on_its_own_signed_inputs():
    x, g, n = _rows()
    net, b = N.ARMS["many"]().eval(), N.blocks(x, g, n)
    flat = torch.cat([b[k][:, -1:] for k in net.use], dim=2).flatten(1)
    with torch.no_grad():
        p = net(b, g, n)
        for k in (0, 7):
            h = torch.nn.functional.gelu(net.l1(flat * net.r[k]) * net.s1[k])
            h = h + torch.nn.functional.gelu(net.l2(h) * net.s2[k])
            assert torch.allclose(p[:, k], h @ net.fc[k] + net.bias[k], atol=1e-5)


@pytest.mark.parametrize("arm", ["centre", "last_centre", "many_centre", "many_days"])
def test_a_centred_arm_has_no_level_of_the_day(arm):
    x, g, n = _rows()
    p = N.ARMS[arm]().eval()(N.blocks(x, g, n), g, n)
    assert N.day_mean(p, g, n).abs().max() < 1e-5


def test_many_vol_has_no_linear_part_in_volatility_and_keeps_the_rest():
    x, g, n = _rows()
    u, free = torch.rand(len(g)), torch.randn(len(g))
    p = N.ARMS["many_vol"]().eval()(N.blocks(x, g, n) | {"vol": u}, g, n)
    c = u - N.day_mean(u, g, n)[g]
    assert N.day_mean(p * c[:, None], g, n).abs().max() < 1e-5
    once = N.unlean(free, u, g, n)
    assert torch.allclose(N.unlean(once + 3 * u + 1, u, g, n), once, atol=1e-3)


def test_half_of_many_two_sees_the_last_day_alone():
    x, g, n = _rows()
    net, far = N.ARMS["many_two"]().eval(), x.clone()
    far[:, :-1] += torch.randn_like(far[:, :-1])
    with torch.no_grad():
        p, q = net(N.blocks(x, g, n), g, n), net(N.blocks(far, g, n), g, n)
    assert torch.allclose(p[:, :8], q[:, :8], atol=1e-5) and (p[:, 8:] - q[:, 8:]).abs().max() > 1e-3


def test_the_frozen_model_scores_a_day_as_the_trainer_does_and_sees_no_later_day():
    rng, z = np.random.default_rng(0), np.load(Q.FROZEN)
    days, coins = pd.date_range("2026-01-01", periods=90), [f"C{i}" for i in range(30)]
    m = {"c": pd.DataFrame(np.exp(rng.normal(0, 0.03, (90, 30)).cumsum(axis=0)), days, coins)}
    uni = pd.DataFrame(True, days, coins)
    uni.iloc[80, 3] = False
    x = z["med"] + z["mad"] * rng.normal(size=(90, 30, N.FEATS)).astype(np.float32)
    got = Q.signal(m, uni, x, list(z["names"]), np.array([80]))
    later, m2 = x.copy(), {"c": m["c"].copy()}
    later[81:], m2["c"].iloc[81:] = 0.0, 1.0
    for a, b in zip(got, Q.signal(m2, uni, later, list(z["names"]), np.array([80])), strict=True):
        assert a.iloc[80].notna().sum() == 29 and np.isnan(a.iloc[80, 3]) and a.iloc[80].equals(b.iloc[80])
    c = [i for i in range(30) if i != 3]
    net = N.ARMS["many_vol"]()
    net.load_state_dict({k[4:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("s20/")})
    w = torch.from_numpy(np.clip((x[73:81][:, c] - z["med"]) / z["mad"], -3, 3).astype(np.float16)).float()
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().iloc[80, c].rank(pct=True).to_numpy(np.float32)
    g, n = torch.zeros(29, dtype=torch.long), torch.tensor([29.0])
    with torch.no_grad():
        p = net.eval()(N.blocks(w.transpose(0, 1), g, n) | {"vol": torch.from_numpy(vol)}, g, n).mean(1)
    assert np.allclose(got[0].iloc[80, c], pd.Series(p.numpy()).rank(pct=True))


def test_the_paper_runner_refuses_another_first_day(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["arch_paper.py", "root", "--start", "2026-07-01"])
    with pytest.raises(SystemExit, match="starts on"):
        Q.main()


@pytest.mark.parametrize("arm", ["many_att", "many_pos", "many_prob_pos"])
def test_an_arm_with_a_history_starts_as_many_and_can_read_all_days(arm):
    x, g, n = _rows()
    b = N.blocks(x, g, n)
    torch.manual_seed(5)
    many = N.ARMS["many"]().eval()
    torch.manual_seed(5)
    net = N.ARMS[arm]().eval()
    with torch.no_grad():
        assert torch.allclose(net(b, g, n), many(b, g, n), atol=1e-6)
        torch.nn.init.normal_(net.history.out.weight)
        far = x.clone()
        far[:, 0] += 5 * torch.randn_like(far[:, 0])
        assert (net(b, g, n) - net(N.blocks(far, g, n), g, n)).abs().max() > 1e-3


def test_the_position_bias_starts_by_leaning_to_the_near_days_and_learns():
    h = torch.zeros(2, N.BACK, 64)                                # equal days: the bias alone decides
    flat, near = (N.History(b) for b in (False, True))
    assert torch.allclose(flat.weights(h), torch.full((2, 4, N.BACK), 1 / N.BACK))
    w = near.weights(h)
    assert (w.diff(dim=2) > 0).all() and torch.allclose((w[0, 0, -1] / w[0, 0, -2]).log(), torch.tensor(1.0))
    assert near.bias.requires_grad and near.bias.shape == (4, N.BACK)


def test_the_loss_of_a_side_is_the_mean_of_the_days_cross_entropies():
    _, g, n = _rows()
    p, up = torch.randn(len(g), 3), (torch.rand(len(g)) > 0.5).float()
    s = torch.sigmoid(p)
    e = -(up[:, None] * s.log() + (1 - up[:, None]) * (1 - s).log())
    want = torch.stack([e[g == d].mean() for d in range(3)]).mean()
    assert torch.allclose(T.side_loss(p, up, g, n), want, atol=1e-5)


def test_a_probability_arm_is_trained_on_its_side_and_gives_probabilities(tmp_path, monkeypatch):
    days, coins = pd.date_range("2025-01-01", periods=60), 12
    rng = np.random.default_rng(0)
    ok, path = np.ones((60, coins), bool), rng.normal(0.05, 0.02, (60, coins, 5)).astype(np.float32)
    ok[:8] = False
    (tmp_path / "arch").mkdir()
    np.savez(tmp_path / "arch" / "meta.npz", days=days.to_numpy(), ok=ok, full=ok, path=path, vol=np.ones((60, coins)))
    np.save(tmp_path / "arch" / "2025Q1.npy", rng.normal(size=(60, coins, N.FEATS)).astype(np.float16))
    tr, va, te = (np.isin(np.arange(60), k) for k in (range(8, 40), range(40, 50), range(50, 60)))
    monkeypatch.setattr(T.R, "folds", lambda d: [(pd.Period("2025Q1"), tr, va, te)])
    data = T.Data(str(tmp_path), pd.Period("2025Q1"))
    b, g, n, y = data.batch([20, 21], data.full)
    assert torch.equal(b["up"], (y > 0).float()) and b["up"].mean() > 0.9
    assert torch.equal(N.day_mean(b["win"], g, n), torch.tensor([0.5, 0.5]))
    monkeypatch.setattr(N, "LR", {"many_up": 3e-3, "many_prob": 3e-4})                # few steps here
    avg = torch.from_numpy(path[20:22].mean(axis=2)).flatten()                       # the mean of the five prices
    assert torch.allclose(b["mean"], avg) and torch.equal(b["win_mean"], (avg > torch.cat(
        [avg[k].quantile(0.5).expand(coins) for k in (g == 0, g == 1)])).float())
    assert torch.equal(b["next"], torch.from_numpy(path[20:22, :, 0]).flatten())      # the first day's move
    grids, _, _ = T.train(data, ["many_up", "many_prob"], 0, 30)
    assert grids["many_up"].shape == (10, coins) and np.median(grids["many_up"]) > 0.6     # most rose
    assert abs(np.median(grids["many_prob"]) - 0.5) < 0.1                             # half, by the label


def test_the_probability_reader_tells_true_probabilities_from_boasts():
    sys.path.insert(0, str(LAB.parent / "docs/audit/2026-12-25-prob/readers"))
    import prob
    rng, days = np.random.default_rng(1), pd.date_range("2025-01-01", periods=300)
    p = rng.uniform(0.3, 0.7, (300, 100))
    move = pd.DataFrame(np.where(rng.uniform(size=p.shape) < p, 0.02, -0.02), days)
    true, _ = prob.numbers(pd.DataFrame(p, days), move, "up")
    assert true["ece"] < 0.01 and true["skill"] > 0.03 and 0.58 < true["auc in a day"] < 0.66
    boast, _ = prob.numbers(pd.DataFrame(np.where(p > 0.5, 0.95, 0.05), days), move, "up")
    assert boast["ece"] > 0.3 and boast["skill"] < 0 and abs(boast["hit"] - true["hit"]) < 1e-9
    gone = move.copy()
    gone.iloc[:, :50] = np.nan                                     # no move yet: the row is left out
    assert prob.numbers(pd.DataFrame(p, days), gone, "up")[0]["rows"] == 300 * 50


def test_the_mean_arms_are_trained_on_the_mean_of_the_five_prices(monkeypatch):
    x, g, n = _rows()
    y, mean, first, seen = torch.randn(len(g)), torch.randn(len(g)), torch.randn(len(g)), {}

    class Two:
        dev, full, ok = "cpu", np.ones((1, 9), bool), np.ones((1, 9), bool)
        tr, va, te = np.array([True]), np.array([False]), np.array([False])

        def batch(self, days, mask):
            side = {"win": (y > 0).float(), "win_mean": (mean > 0).float()}
            return N.blocks(x, g, n) | {"mean": mean, "next": first} | side, g, n, y

    monkeypatch.setattr(T, "loss_of", lambda p, t, g: seen.setdefault("mse", t) is None or p.sum())
    monkeypatch.setattr(T, "side_loss", lambda p, t, g, n: seen.setdefault("side", t) is None or p.sum())
    T.train(Two(), ["many_mean", "many_prob_mean"], 0, 1)
    assert torch.equal(seen["mse"], mean) and torch.equal(seen["side"], (mean > 0).float())
    seen.clear()
    T.train(Two(), ["many_next"], 0, 1)
    assert torch.equal(seen["mse"], first)
