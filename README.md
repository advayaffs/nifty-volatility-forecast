# Does past volatility add anything to India VIX?

**Question.** India VIX is the options market's own volatility forecast. Can a simple model built on past Nifty prices improve it for the next day?

**Answer.** Yes. Over 2,327 out-of-sample days from July 2017 to December 2026, combining the two cut forecast error by 8% against a rescaled VIX (Diebold-Mariano t = -3.2).

![Average forecast error by model](forecast_error.png)

## Results

Lower is better for QLIKE and the interval score. The t-statistic compares HAR + VIX with each model; below -1.96 means HAR + VIX is better at the 5% level.

| Model | QLIKE | t-statistic | 80% band held | Average band | Interval score |
|---|---:|---:|---:|---:|---:|
| Rolling 22 days | 0.448 | -4.2 | 80.2% | 1.21% | 3.54 |
| EWMA (0.94) | 0.430 | -4.1 | 80.0% | 1.18% | 3.52 |
| Raw VIX | 0.421 | -6.8 | 79.3% | 1.09% | 3.44 |
| Rescaled VIX | 0.385 | -3.2 | 79.2% | 1.12% | 3.44 |
| HAR (past volatility only) | 0.382 | -1.8 | 80.4% | 1.12% | 3.47 |
| **HAR + VIX** | **0.354** | | 79.6% | 1.12% | **3.42** |

**What did not work**

- The gain over HAR alone is not significant at 5% on the main measure (t = -1.8).
- HAR + VIX was not best every year. HAR alone won in 2019, 2025 and 2026.
- The 80% bands barely improve, so a better variance forecast changed the final range only slightly.

**Checks**

- Excluding 2020, the result against rescaled VIX still holds (t = -3.0).
- With squared daily returns as the target, HAR + VIX still comes first (t = -2.1 against rescaled VIX, -2.6 against HAR).
- VIX-implied variance averaged 1.15 times realised variance, so raw VIX runs high.

## Method

- **Target:** overnight return squared plus the Garman-Klass range estimate for the session.
- **HAR:** regress log variance on its past day, week and month averages (Corsi, 2009).
- **HAR + VIX:** add the previous close of India VIX.
- **Out of sample:** train on at least 750 days, refit every 21 days, and use only data up to the previous close. A test changes all future prices and confirms that no earlier forecast moves.
- **Loss:** QLIKE, which stays reliable when true variance is only estimated (Patton, 2011). Standard errors are Newey-West with 10 lags.
- **No tuning:** the models and settings are standard ones, fixed before the first run.

## Run

```bash
pip install -r requirements.txt
python fetch_data.py
pytest -q
python nifty_vol.py        # the main table and the 2020 check
python robustness.py       # the squared-return check
python chart.py
```

## Live forecasts

After each close, `forecast_today.py` writes the next day's 80% band to `ledger.csv` and scores the last one. Push each forecast before 9:15 am, so the public push time shows that it came first.

```bash
python forecast_today.py --add 2026-12-18 OPEN HIGH LOW CLOSE VIX
```

## Limitations

- Daily ranges are a noisy measure of volatility. One-minute data would be better.
- India VIX looks 30 days ahead, so using it for one day is a stretch that the regression only partly corrects.
- Prices come from a [community copy](https://github.com/BennyThadikaran/eod2_data) of NSE daily reports. They are downloaded, not stored here.
- A better volatility forecast is not a trading profit. Option costs are not modelled.

This is research, not investment advice.
