# SPY + basis carry

B9339 Systematic Investment Strategies, final project.

The strategy holds SPY at 100% of capital and adds a position in 30-day VIX futures exposure equal to minus the smoothed futures premium. The premium is the 3-day exponential average of `f30 / VIX - 1`, observed at the close. A weight set at the close of day t earns the supplied market return on day t+1.

Over 4 January 2008 to 31 May 2024:

- annualised return 20.19524%
- annualised volatility 21.01234%
- Sharpe ratio 0.96111 (SPY: 0.58630)
- maximum drawdown −35.12580% (SPY: −51.48148%)

The course sample strategy has a higher Sharpe, 1.53123, with flat days counted as cash. Its rule is not disclosed. This strategy is fully specified.

## Reproduce

Python 3.12. From this directory:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
MPLCONFIGDIR=.mplcache .venv/bin/python scripts/run_all.py
MPLCONFIGDIR=.mplcache .venv/bin/python scripts/final_choice.py
```

`run_all.py` audits the data, checks the sample strategy, backtests the candidate strategies, and writes `outputs/results.json`, the tables, the figures, and the daily returns and weights. `final_choice.py` reruns that pipeline and writes the recommended strategy's statistics, daily returns, and daily weights.

Both scripts read `project.data.xlsx`.

## Files

| Path | Contents |
| --- | --- |
| `project.data.xlsx` | Course data, sheets `project.data` and `project.sampleStrategy` |
| `scripts/run_all.py` | Audit, benchmark, candidate backtests, selection, robustness |
| `scripts/final_choice.py` | Recommended-strategy statistics and daily files |
| `outputs/results.json` | All reported statistics |
| `outputs/recommended_returns_daily.csv` | Daily returns of the recommended strategy |
| `outputs/recommended_weights_daily.csv` | Daily SPY and f30 weights |
| `report/final_report.pdf` | Write-up |
| `report/pitch_book.pdf` | Pitch book |

## Data treatment

Two interior missing `f30w_ret` values, on 2022-10-04 and 2023-03-20, are filled with the percentage change in the f30 level. The first row is missing by construction and is not filled. VIX and VVIX are signals only. The traded assets are SPY and the constant-maturity VIX futures exposure.
