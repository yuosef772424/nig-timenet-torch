"""FrameView: contiguous rows of a frame over the coins, and frame QC masks = any marked base bar."""

import numpy as np

from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.settings import StoreSettings


def test_frame_view_layout_and_qc(tmp_path):
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 3}}, coins=("P1USDT", "P2USDT"),
                      out=str(tmp_path / "s"), workers=1)
    build_store(s)
    st = open_store(tmp_path / "s")
    base = FrameView(st)
    assert base.n == sum(len(st.bars(n)["ts"]) for n in st.coins)
    hour = FrameView(st, "1h")
    a, b = hour.span("P2USDT")
    assert b == hour.n and np.array_equal(hour.ts[a:b], st.bars("P2USDT", frame="1h")["ts"])
    assert (hour.coin[a:b] == 1).all() and np.array_equal(hour.close_ts - hour.ts, np.full(hour.n, 3_600_000))
    # mark one base bar: exactly the frame bar holding it becomes suspect
    q = np.load(tmp_path / "s" / "qc" / "off_grid.npy")
    q[:] = False
    q[5] = True                                    # P1USDT base row 5 (synthetic starts on a full hour)
    np.save(tmp_path / "s" / "qc" / "off_grid.npy", q)
    st = open_store(tmp_path / "s")
    m = FrameView(st, "1h").qc("off_grid")
    t5 = st.bars("P1USDT")["ts"][5]
    hit = np.flatnonzero(m)
    assert len(hit) == 1 and hour.ts[hit[0]] == t5 // 3_600_000 * 3_600_000
