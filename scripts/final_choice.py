"""Statistics for the strategy recommended after the robustness review (SPY + 1x f30 carry)."""
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
g = runpy.run_path(str(ROOT / "scripts" / "run_all.py"))   # re-runs pipeline (fast) and exposes helpers
stats, pnl, IDX, R, C, T, IS_END = g["stats"], g["pnl"], g["IDX"], g["R"], g["C"], g["T"], g["IS_END"]
spy_ret, sharpe, turnover = g["spy_ret"], g["sharpe"], g["turnover"]
res = json.loads((ROOT / "outputs" / "results.json").read_text())
NAME = "SPY_plus_1.0x_f30_carry"
W = C[NAME]["W"]
r = R[NAME]
out = {"name": NAME, "rule": C[NAME]["desc"], "stats": stats(r), "stats_IS": stats(r.loc[:IS_END]),
       "stats_OOS": stats(r.loc["2016":]), "turnover": turnover(W),
       "avg_abs_f30_weight": float(W["f30"].abs().loc[IDX].mean()),
       "share_days_long_f30": float((W["f30"].loc[IDX] > 0).mean()),
       "costs": {f"{c}bp": sharpe(pnl(W, c).loc[IDX]) for c in [0, 1, 2, 5, 10, 20]},
       "delay": {f"{k}d": sharpe(pnl(W, 0, delay=k).loc[IDX]) for k in [1, 2, 3]}}
X = np.column_stack([np.ones(len(IDX)), spy_ret.loc[IDX]])
coef, *_ = np.linalg.lstsq(X, r.to_numpy(), rcond=None)
resid = r.to_numpy() - X @ coef
se = np.sqrt(np.diag(resid.var(ddof=2) * np.linalg.inv(X.T @ X)))
out["alpha_regression"] = {"alpha_annual": float(coef[0] * 252), "alpha_tstat": float(coef[0] / se[0]),
                           "beta": float(coef[1]), "beta_tstat": float(coef[1] / se[1]),
                           "r2": float(1 - resid.var() / r.var())}
rng = np.random.default_rng(7)
a_, b_ = r.to_numpy(), spy_ret.loc[IDX].to_numpy()
diffs = []
for _ in range(2000):
    st = rng.integers(0, len(a_) - 21, size=len(a_) // 21 + 1)
    ii = np.concatenate([np.arange(s, s + 21) for s in st])[: len(a_)]
    diffs.append(a_[ii].mean() / a_[ii].std() - b_[ii].mean() / b_[ii].std())
diffs = np.array(diffs) * np.sqrt(252)
out["bootstrap_sharpe_diff_vs_SPY"] = {"mean": float(diffs.mean()), "p05": float(np.percentile(diffs, 5)),
                                       "p95": float(np.percentile(diffs, 95)), "share_positive": float((diffs > 0).mean())}
vix = g["d"]["VIX"].loc[IDX]
bsig = g["basis"][30].shift(1).loc[IDX]
reg = {}
for nm, m in {"VIX < 15": vix < 15, "15 <= VIX < 25": (vix >= 15) & (vix < 25), "VIX >= 25": vix >= 25,
              "prior basis < 0": bsig < 0, "prior basis >= 0": bsig >= 0}.items():
    reg[nm] = {"days": int(m.sum()), "final_ann": float(r[m].mean() * 252), "SPY_ann": float(b_[m.to_numpy()].mean() * 252)}
worst = b_ <= np.quantile(b_, 0.05)
best = b_ >= np.quantile(b_, 0.95)
reg["worst 5% SPY days"] = {"final_mean": float(r.to_numpy()[worst].mean()), "SPY_mean": float(b_[worst].mean())}
reg["best 5% SPY days"] = {"final_mean": float(r.to_numpy()[best].mean()), "SPY_mean": float(b_[best].mean())}
out["regimes"] = reg
out["worst_days"] = {str(k.date()): float(v) for k, v in r.nsmallest(5).items()}
eq = (1 + r).cumprod()
dd = eq / eq.cummax() - 1
trough = dd.idxmin()
peak = eq.loc[:trough].idxmax()
rec = dd.loc[trough:][dd.loc[trough:] >= 0]
out["max_dd_window"] = {"peak": str(peak.date()), "trough": str(trough.date()),
                        "recovered": str(rec.index[0].date()) if len(rec) else "not recovered"}
spy_eq = (1 + spy_ret.loc[IDX]).cumprod()
sdd = spy_eq / spy_eq.cummax() - 1
st_ = sdd.idxmin()
out["spy_max_dd_window"] = {"peak": str(spy_eq.loc[:st_].idxmax().date()), "trough": str(st_.date())}
yt = pd.read_csv(ROOT / "outputs" / "tables" / "yearly_returns.csv", index_col=0)
fin_y = (1 + r).groupby(r.index.year).prod() - 1
yt["recommended"] = fin_y
yt.to_csv(ROOT / "outputs" / "tables" / "yearly_returns.csv")
out["years_beats_spy"] = int((yt["recommended"] > yt["SPY"]).sum())
res["recommended"] = out
(ROOT / "outputs" / "results.json").write_text(json.dumps(res, indent=2, default=str))
pd.DataFrame({"recommended": r}).to_csv(ROOT / "outputs" / "recommended_returns_daily.csv")
W.loc[IDX].to_csv(ROOT / "outputs" / "recommended_weights_daily.csv")

# figures for the recommended strategy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
g2 = g
FIG = ROOT / "outputs" / "figures"
series = {"SPY buy-and-hold": spy_ret.loc[IDX], "Sample strategy (flat days = 0)": g["sample_flat0"],
          "SPY + carry overlay (recommended)": r, "Carry sleeve alone": g["sleeve"]}
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for k, v in series.items():
    (1 + v).cumprod().plot(ax=ax, lw=1.1, label=k)
ax.set_yscale("log")
ax.set_ylabel("growth of $1 (log scale)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "growth_recommended.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for k, v in series.items():
    if k != "Carry sleeve alone":
        g["drawdown"](v).plot(ax=ax, lw=1.0, label=k)
ax.set_ylabel("drawdown")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "drawdowns_recommended.png", dpi=200); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
x = np.arange(len(yt))
ax.bar(x - 0.2, yt["recommended"] * 100, 0.4, label="SPY + carry", color="#2b6cb0")
ax.bar(x + 0.2, yt["SPY"] * 100, 0.4, label="SPY", color="#a0aec0")
ax.set_xticks(x); ax.set_xticklabels(yt.index, rotation=45, fontsize=7)
ax.set_ylabel("calendar-year return (%)"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "yearly_recommended.png", dpi=200); plt.close(fig)
print(json.dumps(out, indent=1, default=str))
print(yt.round(4).to_string())
