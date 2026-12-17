"""Can past prices add anything to India VIX when forecasting Nifty's next-day variance?

Every forecast for day t uses data up to the close of day t-1 only.
Run: python nifty_vol.py --data data          (needs nifty50.csv and indiavix.csv)
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_TRAIN = 750        # about three years before the first forecast
REFIT = 21               # refit the regressions about monthly
MODELS = ["Rolling 22d", "EWMA 0.94", "Raw VIX", "HAR", "Scaled VIX", "HAR + VIX"]


def load(folder):
    n = pd.read_csv(Path(folder) / "nifty50.csv", parse_dates=["Date"]).set_index("Date")
    v = pd.read_csv(Path(folder) / "indiavix.csv", parse_dates=["Date"]).set_index("Date")
    d = n[["Open", "High", "Low", "Close"]].join(v["Close"].rename("VIX"), how="inner").sort_index()
    bad = (d.High < d[["Open", "Close"]].max(axis=1)) | (d.Low > d[["Open", "Close"]].min(axis=1))
    if bad.any() or d.isna().any().any() or not d.index.is_unique:
        raise ValueError("price data failed basic checks")
    return d


def daily_variance(d):
    """Overnight move squared plus the Garman-Klass estimate for the session."""
    overnight = np.log(d.Open / d.Close.shift())
    hl, co = np.log(d.High / d.Low), np.log(d.Close / d.Open)
    return overnight ** 2 + 0.5 * hl ** 2 - (2 * math.log(2) - 1) * co ** 2


def features(d):
    f = pd.DataFrame(index=d.index)
    f["ret"], f["rv"] = np.log(d.Close / d.Close.shift()), daily_variance(d)
    lag = f["rv"].shift()                                    # yesterday and earlier only
    f["d"], f["w"], f["m"] = (np.log(lag.rolling(n).mean()) for n in (1, 5, 22))
    f["vix_var"] = (d.VIX.shift() / 100) ** 2 / 252          # yesterday's close of VIX
    f["v"] = np.log(f["vix_var"])
    f["Rolling 22d"] = lag.rolling(22).mean()
    f["EWMA 0.94"] = lag.ewm(alpha=0.06, adjust=False).mean()
    f["Raw VIX"] = f["vix_var"]
    return f.dropna()


def forecast_row(train, row, cols):
    """OLS on log variance, turned back into a variance with the train residuals."""
    X = np.column_stack([np.ones(len(train)), train[cols]])
    y = np.log(train["rv"].to_numpy())
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    smear = np.exp(y - X @ b).mean()                         # Duan's smearing factor
    return np.exp(np.column_stack([np.ones(len(row)), row[cols]]) @ b) * smear


def walk_forward(f):
    out = f.iloc[FIRST_TRAIN:][["ret", "rv", "Rolling 22d", "EWMA 0.94", "Raw VIX"]].copy()
    sets = {"HAR": ["d", "w", "m"], "Scaled VIX": ["v"], "HAR + VIX": ["d", "w", "m", "v"]}
    for name, cols in sets.items():
        parts = [forecast_row(f.iloc[:i], f.iloc[i:i + REFIT], cols)
                 for i in range(FIRST_TRAIN, len(f), REFIT)]
        out[name] = np.concatenate(parts)
    return out


def qlike(actual, forecast):
    """Standard variance loss. Zero is perfect; under-forecasting costs more."""
    r = actual / forecast
    return r - np.log(r) - 1


def dm_test(a, b, lags=10):
    """Diebold-Mariano t-statistic with Newey-West errors. Negative: a is better."""
    x = np.asarray(a - b)
    e, n = x - x.mean(), len(x)
    var = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return x.mean() / math.sqrt(var / n)


def bands(out, model, level=0.8, window=500):
    """Bands for the close-to-close move, scaled by past standardised moves only."""
    z = (out["ret"].abs() / np.sqrt(out[model]))
    width = z.shift().rolling(window).quantile(level) * np.sqrt(out[model])
    ok = width.notna()
    inside = out["ret"].abs()[ok] <= width[ok]
    a = 1 - level
    score = 2 * width[ok] + 2 / a * (out["ret"].abs()[ok] - width[ok]).clip(lower=0)
    return inside, width[ok], score


def report(out):
    loss = pd.DataFrame({m: qlike(out["rv"], out[m]) for m in MODELS})
    rows = []
    for m in MODELS:
        inside, width, score = bands(out, m)
        rows.append({"model": m, "QLIKE": loss[m].mean(), "DM vs HAR + VIX": np.nan if m == "HAR + VIX" else dm_test(loss["HAR + VIX"], loss[m]),
                     "80% band held": inside.mean(), "avg band ±%": 100 * width.mean(), "interval score %": 100 * score.mean()})
    return loss, pd.DataFrame(rows).set_index("model")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    out = walk_forward(features(load(p.parse_args().data)))
    loss, table = report(out)
    print(f"{len(out)} out-of-sample days, {out.index[0]:%d %b %Y} to {out.index[-1]:%d %b %Y}\n")
    print(table.round(4).to_string())
    print("\nQLIKE by year\n" + loss.groupby(loss.index.year).mean().round(3).to_string())
    print("\nHAR vs Scaled VIX, DM t =", round(dm_test(loss["HAR"], loss["Scaled VIX"]), 2))
    print("Average VIX-implied variance / realised:", round(out["Raw VIX"].mean() / out["rv"].mean(), 2))
    calm = loss[out.index.year != 2020]
    print("Excluding 2020, HAR + VIX vs Scaled VIX, DM t =", round(dm_test(calm["HAR + VIX"], calm["Scaled VIX"]), 2))


if __name__ == "__main__":
    main()
