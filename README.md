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

## Part 2: 2.66 million one-minute bars

I collected one-minute bars for Nifty, Sensex, Bank Nifty, India VIX and the NIFTYBEES fund from January 2021 to October 2026. They answer three follow-up questions.

**Does one-minute data sharpen the forecast? A little.** One-minute data plus VIX had the lowest error on all three indices, over about 855 out-of-sample days each. But the gain over daily high-low ranges was only about 1 to 2% and not significant.

| QLIKE (lower is better) | Nifty | Sensex | Bank Nifty |
|---|---:|---:|---:|
| Rescaled VIX | 0.380 | 0.404 | 0.315 |
| Daily ranges + VIX | 0.347 | 0.370 | 0.300 |
| **One-minute + VIX** | **0.344** | **0.366** | **0.294** |
| t-statistic against rescaled VIX | -1.7 | -1.9 | -2.0 |

**Do big moves continue or reverse? Neither.** I looked at every 15-minute move over twice the normal size for its time of day. On Nifty there were 2,331, and the next 15 minutes went the same way 50.8% of the time. The average follow-through was 0.6 basis points (95% interval -0.1 to 1.4), or about 1.6 points with Nifty at 25,700. Sensex and Bank Nifty looked the same. Splitting by expiry day, time of day or period showed nothing large enough to pay trading costs.

**When does Nifty move?** The first 15 minutes hold 17% of the session's variance, over four times an even share. The first hour holds 33%.

**Does early volume predict the day?** I expected the first three candles to reach about 80% of the previous day's volume. On NIFTYBEES they did not: the median was 8% for 5-minute candles and 18% for 15-minute candles. Early volume does rank busy days well (rank correlation 0.78 and 0.85).

**A data error worth checking for:** India VIX on 1 March 2021 was stored 100 times too small. That single day doubled the VIX model's error until it was found by comparing against NSE's daily record.

```bash
python minute_vol.py --data FOLDER
python big_moves.py --data FOLDER
python time_of_day.py --data FOLDER
```

The one-minute files come from a broker feed, so they are not published. Full output is in `results/`.

## Live forecasts

After each close, `forecast_today.py` writes the next day's 80% band to `ledger.csv` and scores the last one. Push each forecast before 9:15 am, so the public push time shows that it came first.

```bash
python forecast_today.py --add 2026-12-18 OPEN HIGH LOW CLOSE VIX
```

## Limitations

- Part 1 uses daily ranges, a noisier measure of volatility than one-minute data.
- India VIX looks 30 days ahead, so using it for one day is a stretch that the regression only partly corrects.
- Prices come from a [community copy](https://github.com/BennyThadikaran/eod2_data) of NSE daily reports. They are downloaded, not stored here.
- A better volatility forecast is not a trading profit. Option costs are not modelled.

This is research, not investment advice.
