"""Final project pipeline.

Steps: data audit -> benchmark (instructor's sample strategy) -> candidate library ->
in-sample / out-of-sample selection -> final strategy, robustness, regimes -> tables, figures, results.json.

Timing convention (no look-ahead): the volatility indices are published at the close; a weight decided with
information up to and including the close of day t is applied to the returns realised on day t+1.

Usage (from the repo root):  python scripts/run_all.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, TAB, FIG = ROOT / "outputs", ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
for p in (TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)
ANN = 252
IS_END = "2015-12-31"          # in-sample window used for every selection decision
plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 9})
res: dict = {}

# ============================================================================ 1. data and audit
book = pd.read_excel(ROOT / "project.data.xlsx", sheet_name=None)
raw = book["project.data"].copy()
raw["Date"] = pd.to_datetime(raw["Date"])
audit: dict = {"rows": int(len(raw)), "duplicate_dates": int(raw["Date"].duplicated().sum())}
d = raw.drop_duplicates("Date", keep="last").sort_values("Date").set_index("Date")
audit["start"], audit["end"] = str(d.index[0].date()), str(d.index[-1].date())
audit["missing_counts"] = {k: int(v) for k, v in d.isna().sum().items() if v > 0}
audit["first_valid"] = {c: str(d[c].first_valid_index().date()) for c in
                        ["f150", "f180", "f210", "f240", "F6", "F7", "F8", "F9"]}
audit["internal_gaps_after_first_valid"] = {
    c: int(d[c].loc[d[c].first_valid_index():].isna().sum()) for c in ["f180", "f210", "f240"]}
audit["f30w_ret_missing_dates"] = [str(x.date()) for x in d.index[d["f30w_ret"].isna()]]
audit["F6_missing_sample"] = [str(x.date()) for x in d.index[d["F6"].isna()][:6]]
MATS = [30, 60, 90, 120, 150]
spy_ret = d["SPY"].pct_change()
RET = pd.DataFrame({"SPY": spy_ret, **{f"f{m}": d[f"f{m}w_ret"] for m in MATS}})
# Two interior missing f30 market returns: the f30 level and F1/F2 are present, so we approximate the missing
# market return by the change in the constant-maturity level and flag it (sensitivity: set to zero instead).
miss = d["f30w_ret"].isna() & d["f30w_ret"].shift(1).notna()
audit["f30w_ret_fill_level_change"] = {str(k.date()): float(v) for k, v in d["f30"].pct_change()[miss].items()}
RET.loc[miss, "f30"] = d["f30"].pct_change()[miss]
lvl = d["f30"].pct_change()
cmp = pd.concat([lvl.rename("level_change"), d["f30w_ret"].rename("market_return")], axis=1).dropna()
audit["f30_level_change_vs_market_return"] = {"corr": float(cmp.corr().iloc[0, 1]),
                                              "mean_level_change": float(cmp.level_change.mean()),
                                              "mean_market_return": float(cmp.market_return.mean())}
audit["corr_SPY_f30_market_return"] = float(pd.concat([spy_ret, RET["f30"]], axis=1).dropna().corr().iloc[0, 1])
basis_raw = d["f30"] / d["VIX"] - 1
audit["basis_f30_over_vix_minus_1"] = {q: float(basis_raw.quantile(q)) for q in [0.01, 0.25, 0.5, 0.75, 0.99]}
audit["share_days_contango"] = float((basis_raw > 0).mean())
audit["most_inverted_days"] = {str(k.date()): round(float(v), 5) for k, v in basis_raw.nsmallest(5).items()}
audit["richest_days"] = {str(k.date()): round(float(v), 5) for k, v in basis_raw.nlargest(5).items()}
big = RET["f30"].abs().sort_values(ascending=False).index[:5]
audit["largest_f30_market_moves"] = {str(k.date()): {"f30": round(float(RET.loc[k, "f30"]), 5),
                                                     "SPY": round(float(spy_ret.loc[k]), 5)} for k in big}
fx = pd.to_datetime(d["F1x"])
audit["F1_expiry_weekday_counts"] = {int(k): int(v) for k, v in fx.dt.dayofweek.value_counts().items()}
audit["unchanged_quote_days"] = {"VIX": int((d["VIX"].diff() == 0).sum()), "VVIX": int((d["VVIX"].diff() == 0).sum()),
                                 "SPY": int((d["SPY"].diff() == 0).sum())}
res["audit"] = audit

# ============================================================================ 2. helpers
EVAL = d.index >= "2008-01-04"          # first day on which the sample strategy holds a position
IDX = d.index[EVAL]


def pnl(W: pd.DataFrame, cost_bp: float = 0.0, delay: int = 1) -> pd.Series:
    """Return on day t = sum_i W_{i,t-delay} * r_{i,t}; cost charged on turnover at the trade close."""
    W = W.reindex(d.index).fillna(0.0)
    r = (W.shift(delay) * RET[W.columns]).sum(axis=1)
    if cost_bp:
        r = r - W.diff().abs().sum(axis=1).shift(delay) * cost_bp / 1e4
    return r


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    mon = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    s = spy_ret.reindex(r.index)
    return {"n_days": int(len(r)), "ann_return": float(r.mean() * ANN), "ann_vol": float(r.std() * np.sqrt(ANN)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(ANN)), "cagr": float(eq.iloc[-1] ** (ANN / len(r)) - 1),
            "skew": float(r.skew()), "excess_kurtosis": float(r.kurt()), "max_drawdown": float(dd.min()),
            "calmar": float((r.mean() * ANN) / abs(dd.min())), "worst_day": float(r.min()),
            "monthly_hit_rate": float((mon > 0).mean()), "corr_SPY": float(r.corr(s)),
            "beta_SPY": float(np.cov(r, s)[0, 1] / s.var()),
            "expected_shortfall_95": float(r[r <= r.quantile(0.05)].mean())}


def sharpe(r):
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(ANN))


def turnover(W):
    return float(W.reindex(d.index).fillna(0.0).diff().abs().sum(axis=1).loc[IDX].mean() * ANN)


def drawdown(r):
    eq = (1 + r.fillna(0)).cumprod()
    return eq / eq.cummax() - 1

# ============================================================================ 3. benchmark: sample strategy
smp = book["project.sampleStrategy"].copy()
smp["Date"] = pd.to_datetime(smp["Date"])
smp = smp.set_index("Date")
W_smp = smp[["SPY_alloc", "f30_alloc"]].rename(columns={"SPY_alloc": "SPY", "f30_alloc": "f30"}).reindex(d.index)
chk = (pnl(W_smp) - smp["sample_ret"]).abs().max()
held = W_smp.shift(1).loc[IDX].notna().all(axis=1)
sample_active = smp["sample_ret"].reindex(IDX)
sample_flat0 = sample_active.fillna(0.0)
res["benchmark_check"] = {
    "max_abs_err_alloc_prev_day_times_returns": float(chk),
    "days_evaluated": int(len(IDX)), "days_with_position": int(held.sum()),
    "share_days_with_position": float(held.mean()),
    "share_with_position_by_year": {int(k): float(v) for k, v in held.groupby(held.index.year).mean().items()},
    "stats_active_days_only": stats(sample_active.dropna()),
    "stats_flat_days_as_zero": stats(sample_flat0),
    "turnover_ann_when_held": turnover(W_smp.fillna(0.0)),
}
# reverse-engineering the (undisclosed) sample rule
b_ = basis_raw.reindex(W_smp.dropna().index)
fit30 = np.polyfit(-b_, W_smp.dropna()["f30"], 1)
fitS = np.polyfit(-b_, W_smp.dropna()["SPY"], 1)
lin = pd.DataFrame({"f30": fit30[0] * (-basis_raw) + fit30[1], "SPY": fitS[0] * (-basis_raw) + fitS[1]})
r_lin = pnl(lin).loc[IDX]
res["benchmark_reverse_engineering"] = {
    "corr_f30_alloc_vs_minus_basis": float(W_smp["f30"].corr(-basis_raw)),
    "corr_f30_alloc_vs_minus_log_basis": float(W_smp["f30"].corr(-np.log(d["f30"] / d["VIX"]))),
    "corr_SPY_alloc_vs_minus_basis": float(W_smp["SPY"].corr(-basis_raw)),
    "ols_f30_alloc_on_minus_basis": [float(x) for x in fit30], "ols_SPY_alloc_on_minus_basis": [float(x) for x in fitS],
    "linear_rule_sharpe_active_days": sharpe(r_lin[held]), "linear_rule_corr_with_sample": float(r_lin.corr(sample_active)),
}

# ============================================================================ 4. candidate library
basis = {m: d[f"f{m}"] / d["VIX"] - 1 for m in MATS}
slope = d["f60"] / d["f30"] - 1
rv21 = spy_ret.rolling(21).std() * np.sqrt(ANN) * 100
vrp = d["f30"] - rv21
beta_f30 = RET["f30"].rolling(63).cov(RET["SPY"]) / RET["SPY"].rolling(63).var()


def ewm(x, span):
    return x.ewm(span=span, adjust=False).mean() if span > 1 else x


def W(**kw):
    return pd.DataFrame(kw, index=d.index).fillna(0.0)


C: dict[str, dict] = {}


def add(name, frame, desc, family):
    C[name] = {"W": frame, "desc": desc, "family": family}


Z = pd.Series(0.0, index=d.index)
# SPY only (equity timing)
add("SPY_trend_63d", W(SPY=(d["SPY"] / d["SPY"].shift(63) - 1 > 0).astype(float), f30=Z),
    "long SPY when its 63-day return is positive", "equity timing")
add("SPY_when_contango", W(SPY=(basis[30] > 0).astype(float), f30=Z),
    "long SPY when f30 > VIX (contango), else cash", "equity timing")
add("SPY_when_vvix_below_median", W(SPY=(d["VVIX"] < d["VVIX"].expanding(252).median()).astype(float), f30=Z),
    "long SPY when VVIX is below its expanding median", "equity timing")
# f-only carry (one tradeable asset -> not eligible on its own; shown for comparison)
for m in MATS:
    add(f"f{m}_carry_only", W(**{f"f{m}": -basis[m]}), f"short f{m} in proportion to its premium over VIX", "VRP carry")
add("basket_f30_f90_carry_only", W(f30=-basis[30] / 2, f90=-basis[90] / 2),
    "equal short of f30 and f90, sized by premia", "VRP carry")
# eligible: two tradeable assets
for span in [1, 3, 5, 10]:
    b = ewm(basis[30], span)
    add(f"hedged_f30_carry_ema{span}", W(f30=-b, SPY=beta_f30 * b),
        f"short f30 by EMA{span} basis; SPY hedge = 63d beta x basis", "VRP carry, hedged")
bs = ewm(basis[30], 3)
for k in [0.5, 1.0, 1.5]:
    add(f"SPY_plus_{k}x_f30_carry", W(SPY=pd.Series(1.0, index=d.index), f30=-k * bs),
        f"long 1x SPY plus short {k}x f30 sized by EMA3 basis", "equity + carry overlay")
b90 = ewm(basis[90], 3)
add("SPY_plus_1x_f90_carry", W(SPY=pd.Series(1.0, index=d.index), f90=-b90),
    "long 1x SPY plus short 1x f90 sized by EMA3 premium", "equity + carry overlay")
sl = ewm(slope, 3)
add("SPY_plus_slope_carry", W(SPY=pd.Series(1.0, index=d.index), f30=-sl),
    "long 1x SPY plus short f30 sized by EMA3 front slope f60/f30-1", "equity + carry overlay")
gate = (vrp > vrp.expanding(252).median()).astype(float)
add("SPY_plus_vrp_gated_carry", W(SPY=pd.Series(1.0, index=d.index), f30=-bs * gate),
    "long SPY; carry only when f30 minus 21d realised vol is above its expanding median", "equity + carry overlay")
ELIGIBLE = [n for n, c in C.items() if (c["W"].abs() > 0).any().sum() >= 2]

rows, R = [], {}
for n, c in C.items():
    r = pnl(c["W"]).loc[IDX]
    R[n] = r
    st = stats(r)
    st.update({"family": c["family"], "eligible_two_assets": n in ELIGIBLE, "turnover": turnover(c["W"]),
               "sharpe_IS": sharpe(r.loc[:IS_END]), "sharpe_OOS": sharpe(r.loc["2016":]),
               "sharpe_2bp": sharpe(pnl(c["W"], 2).loc[IDX]), "sharpe_5bp": sharpe(pnl(c["W"], 5).loc[IDX]),
               "description": c["desc"]})
    rows.append(pd.Series(st, name=n))
for n, r in {"SPY_buy_and_hold": spy_ret.loc[IDX], "sample_strategy_flat0": sample_flat0}.items():
    st = stats(r)
    st.update({"family": "benchmark", "eligible_two_assets": True, "turnover": np.nan,
               "sharpe_IS": sharpe(r.loc[:IS_END]), "sharpe_OOS": sharpe(r.loc["2016":]),
               "sharpe_2bp": np.nan, "sharpe_5bp": np.nan, "description": n})
    rows.append(pd.Series(st, name=n))
    R[n] = r
T = pd.DataFrame(rows)
T.index.name = "strategy"
T.to_csv(TAB / "candidates.csv")

# ============================================================================ 5. selection (in-sample only)
elig = T.loc[ELIGIBLE]
pick_is = elig["sharpe_IS"].idxmax()
# walk-forward: at the start of each year from 2012, hold next year the eligible strategy with the best Sharpe so far
wf, picks = [], {}
for yr in range(2012, 2025):
    best = max(ELIGIBLE, key=lambda n: sharpe(R[n].loc[:f"{yr - 1}-12-31"]))
    picks[yr] = best
    wf.append(R[best].loc[str(yr)])
wf = pd.concat(wf)
res["selection"] = {"in_sample_end": IS_END, "selected_by_IS_sharpe": pick_is,
                    "IS_sharpe": float(elig.loc[pick_is, "sharpe_IS"]),
                    "OOS_sharpe_of_selected": float(elig.loc[pick_is, "sharpe_OOS"]),
                    "IS_ranking": elig["sharpe_IS"].sort_values(ascending=False).round(5).to_dict(),
                    "walkforward_picks": picks, "walkforward_stats_2012_2024": stats(wf)}
FINAL = pick_is
Wf = C[FINAL]["W"]
rf_ = R[FINAL]

# ============================================================================ 6. final strategy: full statistics
fin = stats(rf_)
fin["turnover"] = turnover(Wf)
fin["avg_gross_exposure"] = float(Wf.abs().sum(axis=1).loc[IDX].mean())
fin["avg_f30_weight"] = float(Wf["f30"].loc[IDX].mean())
res["final_strategy"] = {"name": FINAL, "rule": C[FINAL]["desc"], "stats": fin,
                         "stats_IS": stats(rf_.loc[:IS_END]), "stats_OOS": stats(rf_.loc["2016":])}
bench_stats = {"SPY_buy_and_hold": stats(spy_ret.loc[IDX]), "sample_strategy_flat0": stats(sample_flat0),
               "sample_strategy_active_days": stats(sample_active.dropna())}
res["benchmarks"] = bench_stats
res["comparison_IS_OOS"] = {n: {"IS": sharpe(R[n].loc[:IS_END]), "OOS": sharpe(R[n].loc["2016":])}
                            for n in [FINAL, "SPY_buy_and_hold", "sample_strategy_flat0", "hedged_f30_carry_ema3",
                                      "f30_carry_only"]}

# regression of final returns on SPY (alpha)
import numpy.linalg as la  # noqa: E402
X = np.column_stack([np.ones(len(IDX)), spy_ret.loc[IDX]])
coef, *_ = la.lstsq(X, rf_.to_numpy(), rcond=None)
resid = rf_.to_numpy() - X @ coef
se = np.sqrt(np.diag(resid.var(ddof=2) * la.inv(X.T @ X)))
res["alpha_regression"] = {"alpha_daily": float(coef[0]), "alpha_annual": float(coef[0] * ANN),
                           "alpha_tstat": float(coef[0] / se[0]), "beta": float(coef[1]),
                           "beta_tstat": float(coef[1] / se[1])}

# yearly table
yr_rows = {}
for y in sorted(set(IDX.year)):
    yr_rows[y] = {"final": float((1 + rf_.loc[str(y)]).prod() - 1),
                  "SPY": float((1 + spy_ret.loc[IDX]).loc[str(y)].prod() - 1),
                  "sample_flat0": float((1 + sample_flat0.loc[str(y)]).prod() - 1),
                  "carry_sleeve_only": float((1 + R["f30_carry_only"].loc[str(y)]).prod() - 1)}
YT = pd.DataFrame(yr_rows).T
YT.index.name = "year"
YT.to_csv(TAB / "yearly_returns.csv")
res["years_final_beats_spy"] = int((YT["final"] > YT["SPY"]).sum())
res["n_years"] = int(len(YT))

# ============================================================================ 7. robustness
rob: dict = {}
rob["transaction_costs_sharpe"] = {f"{c}bp": sharpe(pnl(Wf, c).loc[IDX]) for c in [0, 1, 2, 5, 10, 20]}
rob["execution_delay_sharpe"] = {f"delay_{k}d": sharpe(pnl(Wf, 0, delay=k).loc[IDX]) for k in [1, 2, 3]}
# carry multiple
km = {}
for k in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
    Wk = W(SPY=pd.Series(1.0, index=d.index), f30=-k * bs)
    km[str(k)] = {"sharpe": sharpe(pnl(Wk).loc[IDX]), "max_drawdown": stats(pnl(Wk).loc[IDX])["max_drawdown"],
                  "sharpe_IS": sharpe(pnl(Wk).loc[IDX].loc[:IS_END]), "sharpe_OOS": sharpe(pnl(Wk).loc[IDX].loc["2016":])}
rob["carry_multiple"] = km
# EMA span
rob["ema_span_sharpe"] = {str(sp): sharpe(pnl(W(SPY=pd.Series(1.0, index=d.index),
                                               f30=-ewm(basis[30], sp))).loc[IDX]) for sp in [1, 2, 3, 5, 10, 21]}
# maturity used for the carry leg
rob["maturity_sharpe"] = {f"f{m}": sharpe(pnl(W(SPY=pd.Series(1.0, index=d.index),
                                               f30=-ewm(basis[m], 3)).rename(columns={"f30": f"f{m}"})).loc[IDX])
                          for m in MATS}
# signal definition
alts = {"f30/VIX-1 (used)": basis[30], "ln(f30/VIX)": np.log(d["f30"] / d["VIX"]), "f30-VIX (points/100)": (d["f30"] - d["VIX"]) / 100,
        "f60/f30-1": slope, "F2/F1-1": d["F2"] / d["F1"] - 1}
rob["signal_definition_sharpe"] = {k: sharpe(pnl(W(SPY=pd.Series(1.0, index=d.index), f30=-ewm(v, 3))).loc[IDX])
                                   for k, v in alts.items()}
# missing f30 returns set to zero instead of level change
RET_save = RET["f30"].copy()
RET.loc[miss, "f30"] = 0.0
rob["missing_f30_returns_as_zero_sharpe"] = sharpe(pnl(Wf).loc[IDX])
RET["f30"] = RET_save
# subperiods
rob["subperiods"] = {f"{a}-{b}": {"final": sharpe(rf_.loc[a:b]), "SPY": sharpe(spy_ret.loc[IDX].loc[a:b]),
                                  "sample_flat0": sharpe(sample_flat0.loc[a:b])}
                     for a, b in [("2008", "2011"), ("2012", "2015"), ("2016", "2019"), ("2020", "2024")]}
# bootstrap of Sharpe difference vs SPY (block bootstrap, 21-day blocks)
rng = np.random.default_rng(7)
a_, b_ = rf_.to_numpy(), spy_ret.loc[IDX].to_numpy()
nb, L = 2000, 21
diffs = []
for _ in range(nb):
    starts = rng.integers(0, len(a_) - L, size=len(a_) // L + 1)
    ii = np.concatenate([np.arange(s0, s0 + L) for s0 in starts])[: len(a_)]
    diffs.append(a_[ii].mean() / a_[ii].std() * np.sqrt(ANN) - b_[ii].mean() / b_[ii].std() * np.sqrt(ANN))
rob["bootstrap_sharpe_diff_vs_SPY"] = {"mean": float(np.mean(diffs)), "p05": float(np.percentile(diffs, 5)),
                                       "p95": float(np.percentile(diffs, 95)),
                                       "share_positive": float(np.mean(np.array(diffs) > 0))}
res["robustness"] = rob

# ============================================================================ 8. regimes / when it works
reg = {}
vix = d["VIX"].loc[IDX]
for nm, m in {"VIX < 15": vix < 15, "15 <= VIX < 25": (vix >= 15) & (vix < 25), "VIX >= 25": vix >= 25}.items():
    reg[nm] = {"days": int(m.sum()), "final_ann": float(rf_[m].mean() * ANN),
               "SPY_ann": float(spy_ret.loc[IDX][m].mean() * ANN), "sample_ann": float(sample_flat0[m].mean() * ANN)}
bsig = basis[30].shift(1).loc[IDX]          # basis known at the previous close
for nm, m in {"prior basis < 0 (backwardation)": bsig < 0, "prior basis >= 0 (contango)": bsig >= 0}.items():
    reg[nm] = {"days": int(m.sum()), "final_ann": float(rf_[m].mean() * ANN),
               "SPY_ann": float(spy_ret.loc[IDX][m].mean() * ANN), "sample_ann": float(sample_flat0[m].mean() * ANN),
               "carry_sleeve_ann": float(R["f30_carry_only"][m].mean() * ANN)}
worst = spy_ret.loc[IDX] <= spy_ret.loc[IDX].quantile(0.05)
best = spy_ret.loc[IDX] >= spy_ret.loc[IDX].quantile(0.95)
reg["worst 5% SPY days"] = {"days": int(worst.sum()), "final_mean": float(rf_[worst].mean()),
                            "SPY_mean": float(spy_ret.loc[IDX][worst].mean()), "sample_mean": float(sample_flat0[worst].mean())}
reg["best 5% SPY days"] = {"days": int(best.sum()), "final_mean": float(rf_[best].mean()),
                           "SPY_mean": float(spy_ret.loc[IDX][best].mean()), "sample_mean": float(sample_flat0[best].mean())}
res["regimes"] = reg
sleeve = R["f30_carry_only"]
res["carry_sleeve"] = {"stats": stats(sleeve), "turnover": turnover(C["f30_carry_only"]["W"]),
                       "corr_with_SPY": float(sleeve.corr(spy_ret.loc[IDX]))}

# ============================================================================ 9. figures
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True)
ax[0].plot(d.index, d["VIX"], lw=0.6, label="VIX")
ax[0].plot(d.index, d["f30"], lw=0.6, label="f30")
ax[0].legend(frameon=False, fontsize=7)
ax[0].set_ylabel("vol points")
ax[1].fill_between(d.index, basis_raw * 100, 0, lw=0, color="#2b6cb0", alpha=0.7)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel(r"basis $f_{30}/\mathrm{VIX}-1$ (%)")
save(fig, "basis_history.png")

series = {"SPY buy-and-hold": spy_ret.loc[IDX], "Sample strategy (flat = 0)": sample_flat0,
          FINAL.replace("_", " "): rf_, "Carry sleeve only": sleeve}
fig, ax = plt.subplots(figsize=(7.2, 3.2))
for k, v in series.items():
    (1 + v).cumprod().plot(ax=ax, lw=1.1, label=k)
ax.set_yscale("log")
ax.set_ylabel("growth of $1 (log scale)")
ax.legend(frameon=False, fontsize=7)
save(fig, "growth.png")

fig, ax = plt.subplots(figsize=(7.2, 2.8))
for k, v in series.items():
    if k != "Carry sleeve only":
        drawdown(v).plot(ax=ax, lw=1.0, label=k)
ax.set_ylabel("drawdown")
ax.legend(frameon=False, fontsize=7)
save(fig, "drawdowns.png")

fig, ax = plt.subplots(figsize=(6.6, 4.4))
tt = T.sort_values("sharpe_IS")
cols = ["#c05621" if i == FINAL else ("#718096" if not e else "#2b6cb0") for i, e in
        zip(tt.index, tt["eligible_two_assets"])]
ax.barh(range(len(tt)), tt["sharpe_IS"], color=cols)
ax.set_yticks(range(len(tt)))
ax.set_yticklabels(tt.index, fontsize=6)
for v, lab in [(T.loc["SPY_buy_and_hold", "sharpe_IS"], "SPY"), (T.loc["sample_strategy_flat0", "sharpe_IS"], "sample")]:
    ax.axvline(v, color="k", lw=0.6, ls="--")
    ax.text(v, len(tt) - 0.5, lab, fontsize=6, ha="center")
ax.set_xlabel(f"Sharpe ratio, in-sample window 2008 to {IS_END[:4]} (selection criterion)")
save(fig, "insample_sharpe.png")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ks = list(km)
ax[0].plot([float(k) for k in ks], [km[k]["sharpe"] for k in ks], "o-", ms=3)
ax[0].set_xlabel("carry multiple k")
ax[0].set_ylabel("full-sample Sharpe")
ax[1].plot([float(k) for k in ks], [km[k]["max_drawdown"] for k in ks], "o-", ms=3, color="#c05621")
ax[1].set_xlabel("carry multiple k")
ax[1].set_ylabel("max drawdown")
save(fig, "carry_multiple.png")

fig, ax = plt.subplots(figsize=(7.2, 2.6))
rf_.rolling(126).corr(spy_ret.loc[IDX]).plot(ax=ax, lw=1, label="final strategy")
sample_flat0.rolling(126).corr(spy_ret.loc[IDX]).plot(ax=ax, lw=1, label="sample strategy")
ax.axhline(0, color="k", lw=0.5)
ax.set_ylim(-1, 1)
ax.legend(frameon=False, fontsize=7)
ax.set_title("126-day rolling correlation with SPY", fontsize=9)
save(fig, "rolling_corr.png")

fig, ax = plt.subplots(figsize=(7.2, 2.6))
Wf.loc[IDX, "f30"].plot(ax=ax, lw=0.6, color="#2b6cb0")
ax.axhline(0, color="k", lw=0.5)
ax.set_ylabel("f30 weight")
ax.set_title("Carry-leg weight (negative = short VIX futures exposure)", fontsize=9)
save(fig, "carry_weight.png")

fig, ax = plt.subplots(figsize=(6.4, 3.2))
x = np.arange(len(YT))
ax.bar(x - 0.2, YT["final"] * 100, 0.4, label="final", color="#2b6cb0")
ax.bar(x + 0.2, YT["SPY"] * 100, 0.4, label="SPY", color="#a0aec0")
ax.set_xticks(x)
ax.set_xticklabels(YT.index, rotation=45, fontsize=7)
ax.set_ylabel("calendar-year return (%)")
ax.legend(frameon=False, fontsize=7)
save(fig, "yearly.png")

pd.DataFrame({"final": rf_, "SPY": spy_ret.loc[IDX], "sample_flat0": sample_flat0, "carry_sleeve": sleeve,
              "walkforward": wf.reindex(IDX)}).to_csv(OUT / "returns_daily.csv")
Wf.loc[IDX].to_csv(OUT / "final_weights_daily.csv")
(OUT / "results.json").write_text(json.dumps(res, indent=2, default=str))

# console summary
pd.set_option("display.width", 200)
print(T[["family", "sharpe", "sharpe_IS", "sharpe_OOS", "ann_return", "ann_vol", "max_drawdown", "corr_SPY",
         "turnover", "sharpe_5bp"]].sort_values("sharpe_IS", ascending=False).round(4).to_string())
for k in ["benchmark_check", "benchmark_reverse_engineering", "selection", "final_strategy", "comparison_IS_OOS",
          "alpha_regression", "robustness", "regimes", "carry_sleeve"]:
    print("\n##", k)
    print(json.dumps(res[k], indent=1, default=str))
print(YT.round(4).to_string())
print(json.dumps(audit, indent=1, default=str))
