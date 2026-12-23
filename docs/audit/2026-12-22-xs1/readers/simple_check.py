"""Is MASTER a simple signal in disguise? ranks of MASTER against ~35 simple signals; the book on what they explain and on what is left."""
import sys, base64, lzma, glob, re, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/nig-timenet-torch/lab/xs")
import numpy as np, pandas as pd, lightgbm as lgb
import xs_book as B, xs_data as X, xs_run as R
S = "/tmp/claude-0/s/626510371215/scratchpad/"
raw = b""
for p in sorted(glob.glob(S + "pk_*")):
    raw += base64.b64decode(max(open(p).read().split(), key=len))
r = np.frombuffer(lzma.decompress(base64.b85decode(raw)), np.uint8)
import hashlib; assert hashlib.sha256(r.tobytes()).hexdigest() in open(S + "pack_info.txt").read(); print("copy verified")
m = X.load(S + "wideroot"); uni = X.universe(m); y = X.label(m, uni); idx, col = y.index, y.columns
span = slice(*R.JUDGED); r = r.reshape(-1, len(col)).astype(float); r[r == 0] = np.nan
M = pd.DataFrame(np.nan, idx, col); M.loc[span] = r
lc, c, q = np.log(m["c"]), m["c"], m["qv"].where(m["qv"] > 0); d = lc.diff()
bask = d.where(uni).mean(axis=1); bv = bask.rolling(60, min_periods=40).var()
beta = d.rolling(60, min_periods=40).cov(bask).div(bv, axis=0); sd = lambda n: d.rolling(n, min_periods=int(n * .7)).std()
F = {f"MOM{n}": lc - lc.shift(n) for n in (1, 3, 5, 10, 20, 30, 60, 85)}
F |= {"VOL5": sd(5), "VOL20": sd(20), "VOL60": sd(60), "BETA60": beta, "IDIOVOL60": (d.sub(beta.mul(bask, axis=0))).rolling(60, min_periods=40).std(),
      "MAXDAY20": d.rolling(20).max(), "MINDAY20": d.rolling(20).min(), "SKEW60": d.rolling(60, min_periods=40).skew(), "RANGE20": np.log(m["h"] / m["l"]).rolling(20).mean(),
      "MOM30/VOL": (lc - lc.shift(30)) / sd(60), "DIST_HIGH60": lc - np.log(m["h"].rolling(60).max()), "DIST_LOW60": lc - np.log(m["l"].rolling(60).min()),
      "UPDAYS20": (d > 0).rolling(20).mean(), "TURNOVER30": np.log(q.rolling(30, min_periods=25).median()), "TURN5/60": np.log(q.rolling(5).mean() / q.rolling(60, min_periods=40).mean()),
      "TURN1/20": np.log(q / q.rolling(20).mean()), "AMIHUD30": np.log((d.abs() / q).rolling(30, min_periods=25).mean()), "TRADESIZE": np.log((q / m["n"]).rolling(20).mean()),
      "TAKER7": (m["tbq"] / q).rolling(7).mean(), "FUND7": m["fund"].shift(2).rolling(7).mean(), "FUND30": m["fund"].shift(2).rolling(30).mean(),
      "AGE": m["c"].notna().cumsum(), "PRICE": lc, "CLOSE/VWAP": lc - np.log(m["vwap"]), "PV_CORR20": lc.rolling(20).corr(np.log(q)), "BODY": lc - np.log(m["o"])}
rk = lambda s: (lambda k: k.sub(k.mean(axis=1), axis=0).div(k.std(axis=1), axis=0))(s.replace([np.inf, -np.inf], np.nan).where(uni).loc[span].rank(axis=1))
Mz = rk(M); Z = {k: rk(v).fillna(0.0).where(Mz.notna()) for k, v in F.items()}
def book(s):
    f = pd.DataFrame(np.nan, idx, col); f.loc[span] = s
    p = B.pnl(B.weights(f, m, uni), m).loc[span, "net"]; lo, hi = B.block_ci(p.to_numpy())
    qn = p.groupby(p.index.to_period("Q")).sum(); return p, f"{p.mean()*100:+.3f} [{lo*100:+.3f}, {hi*100:+.3f}] {(qn>0).sum()}/8 sharpe {p.mean()/p.std()*365**.5:+.2f}"
pm, t = book(M.loc[span]); print("MASTER", t)
corr = {k: (Mz * v).sum(axis=1).div(Mz.notna().sum(axis=1)).mean() for k, v in Z.items()}; rows, P = [], {}
for k in sorted(corr, key=lambda k: -abs(corr[k])):
    s = np.sign(corr[k]) * Z[k]; p, t = book(s); P[k] = p; res = Mz - corr[k] * Z[k]
    top, bot = Z[k].where(Mz.rank(axis=1, pct=True) > .9).mean(axis=1).mean(), Z[k].where(Mz.rank(axis=1, pct=True) <= .1).mean(axis=1).mean()
    rows.append((k, round(corr[k], 3), round(p.corr(pm), 2), t, round(top, 2), round(bot, 2)))
print(pd.DataFrame(rows, columns=["signal", "rank corr", "pnl corr", "its own book, in MASTER's direction", "top picks z", "bottom picks z"]).to_string(index=False), flush=True)
ref = pd.read_pickle(S + "xs/signals.pkl")
for k in ("RIDGE", "LGB_s0"):
    z = rk(ref[k]); cc = (Mz * z).sum(axis=1).div(Mz.notna().sum(axis=1)).mean(); print(k, "rank corr", round(cc, 3), "pnl corr", round(book(z)[0].corr(pm), 2))
ok = Mz.notna().to_numpy(); Y = Mz.to_numpy()[ok]; A = lambda ks: np.stack([Z[k].to_numpy()[ok] for k in ks], 1)
def split(name, fit):
    f = pd.DataFrame(np.nan, Mz.index, col); a = f.to_numpy().copy(); a[ok] = fit; f = pd.DataFrame(a, Mz.index, col)
    print(f"{name}: explains {100*(1-((Y-fit)**2).sum()/(Y**2).sum()):.0f} % | book on the explained part {book(f)[1]} | on the rest {book(Mz-f)[1]}", flush=True)
fam = {"momentum only (12)": [k for k in F if k.startswith("MOM") or k.startswith("DIST") or k in ("UPDAYS20",)], "risk only (9)": ["VOL5", "VOL20", "VOL60", "BETA60", "IDIOVOL60", "MAXDAY20", "MINDAY20", "SKEW60", "RANGE20"],
       "size and activity": ["TURNOVER30", "TURN5/60", "TURN1/20", "AMIHUD30", "TRADESIZE", "TAKER7", "AGE", "PRICE"], "all, linear": list(F)}
for n, ks in fam.items():
    a = A(ks); split(n, a @ np.linalg.lstsq(a, Y, rcond=None)[0])
qs = np.broadcast_to(np.asarray(Mz.index.to_period("Q").astype(str))[:, None], ok.shape)[ok]; a = A(F); fit = np.zeros(len(Y))
for k in np.unique(qs):
    g = lgb.train({"objective": "mse", "num_leaves": 63, "learning_rate": .05, "min_data_in_leaf": 200, "verbosity": -1, "num_threads": 4, "seed": 0}, lgb.Dataset(a[qs != k], Y[qs != k]), 300); fit[qs == k] = g.predict(a[qs == k])
split("all, trees (each quarter from the others)", fit)
N = pd.DataFrame(P).loc[pm.index]; a = np.c_[np.ones(len(N)), N]; b = np.linalg.lstsq(a, pm, rcond=None)[0]; e = pm.to_numpy() - a[:, 1:] @ b[1:]
print("daily net after a regression on the nets of all simple books:", round(e.mean() * 100, 3), np.round(np.array(B.block_ci(e)) * 100, 3), "R2", round(1 - np.var(e) / pm.var(ddof=0), 2))
