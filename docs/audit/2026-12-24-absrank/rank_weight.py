"""What a rank weight on the squared error does to the forecast (idea ABSRANK). ``python rank_weight.py ROOT`` from the repo root."""
import sys; sys.path[:0]=["lab/xs"]
import numpy as np, pandas as pd, xs_data as X
root=sys.argv[1]; m=X.load(root); uni=X.universe(m) if hasattr(X,"universe") else None
c=m["c"]; H=X.HOLD
y=X.label(m,uni)
vol=c.pct_change(fill_method=None).rolling(30).std().where(uni)
y=y.loc["2022-07":"2026-06"]; y=y[y.notna().sum(axis=1)>=50]; vol=vol.loc[y.index]
y=y.clip(-1,3)
n=y.notna().sum(axis=1)
mk=y.mean(axis=1); tot=np.nanmean((y-np.nanmean(y))**2); print("days",len(y),"coins",n.mean().round(0),"market share of the variance", round(float((mk-mk.mean()).pow(2).mul(n).sum()/n.sum()/tot),3))
r=y.rank(axis=1,ascending=False); u=(r-0.5).div(n,axis=0)
W={"none":u*0+1,"divide by rank (1=best)":1/r,"multiply by rank (1=best)":r,"tails, actual rank":(2*u-1).abs()}
q=vol.rank(axis=1,pct=True)
own=vol.rank(axis=1,ascending=False)  # any function of the inputs as the weight
rng=np.random.default_rng(0); W["tails, a rank known before (vol)"]=(2*(own.sub(0.5).div(n,axis=0))-1).abs()
rows={}
for k,w in W.items():
    rows[k]=[100*float((w*y).where((q>a)&(q<=a+.2)).sum().sum()/w.where((q>a)&(q<=a+.2)&y.notna()).sum().sum()) for a in (0,.2,.4,.6,.8)]
print("best constant forecast, % in 5 days, by volatility fifth (calm .. wild)"); print(pd.DataFrame(rows,index=["calm","2","3","4","wild"]).T.round(2).to_string())
w=W["divide by rank (1=best)"]; s=w.sum(axis=1); print("share of a day's weight on the best 10 coins, divide by rank:", round(float((w.where(r<=10).sum(axis=1)/s).mean()),2))
