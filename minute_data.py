"""Load 1-minute index bars and turn them into clean trading days."""
from pathlib import Path

import numpy as np
import pandas as pd

OPEN, MINUTES = 9 * 60 + 15, 375                         # 9:15 to 15:29


def load(folder, symbol):
    """Return (dates, array of shape days x 375 x 4) of open, high, low, close."""
    cache = Path(folder) / f"{symbol}.npz"
    if cache.exists():
        z = np.load(cache)
        return pd.DatetimeIndex(z["dates"]), z["bars"]
    for name in ("index_1m_all.csv", "extra_1m.csv"):
        parts = [c[c["symbol"] == symbol] for c in pd.read_csv(Path(folder) / name, chunksize=400_000,
                 usecols=["symbol", "date", "time", "open", "high", "low", "close"])]
        d = pd.concat(parts)
        if len(d):
            break
    d["minute"] = d["time"].str[:2].astype(int) * 60 + d["time"].str[3:5].astype(int) - OPEN
    d = d[d["minute"].between(0, MINUTES - 1)].drop_duplicates(["date", "minute"])
    size = d.groupby("date").size()
    d = d[d["date"].isin(size[size >= 360].index)]        # drop holidays' short special sessions
    dates = sorted(d["date"].unique())
    bars = np.full((len(dates), MINUTES, 4), np.nan)
    bars[pd.Categorical(d["date"], dates).codes, d["minute"]] = d[["open", "high", "low", "close"]]
    close = pd.DataFrame(bars[:, :, 3]).ffill(axis=1).bfill(axis=1).to_numpy()
    for k in range(4):                                    # a missing minute means no change
        bars[:, :, k] = np.where(np.isnan(bars[:, :, k]), close, bars[:, :, k])
    if symbol == "INDIA_VIX":                             # 1 March 2021 is stored 100 times too small
        wrong = np.median(bars[:, :, 3], axis=1) < 2
        bars[wrong] *= 100
        print(f"India VIX: rescaled {wrong.sum()} day(s):", *np.array(dates)[wrong])
    np.savez_compressed(cache, dates=np.array(dates, dtype="datetime64[D]"), bars=bars)
    return pd.DatetimeIndex(dates), bars


def realised_variance(bars, step=5):
    """Sum of squared 5-minute returns, averaged over the 5 possible starting minutes."""
    price = np.log(np.concatenate([bars[:, :1, 0], bars[:, :, 3]], axis=1))     # 376 prices
    total = []
    for s in range(step):
        idx = np.unique(np.r_[0, np.arange(s, price.shape[1], step), price.shape[1] - 1])
        total.append((np.diff(price[:, idx], axis=1) ** 2).sum(axis=1))
    return np.mean(total, axis=0)
