"""After a big 15-minute move, does the index continue or reverse?

A move is big if it is over 2 times normal for that time of day, where normal uses
the previous 60 days only. Each day is cut into 25 blocks of 15 minutes. The rule
was fixed before looking at results. 2021-23 is the first look; 2024-26 is the check.

Run: python big_moves.py --data FOLDER
"""
import argparse

import numpy as np
import pandas as pd

import minute_data as md

BLOCK, SIZE, LOOKBACK = 15, 2.0, 60


def blocks(bars):
    """Log return of each 15-minute block: array of days x 25."""
    price = np.log(np.concatenate([bars[:, :1, 0], bars[:, BLOCK - 1::BLOCK, 3]], axis=1))
    return np.diff(price, axis=1)


def events(dates, r, size=SIZE):
    """One row per big move, with the next block's return in the same direction (bps)."""
    normal = pd.DataFrame(np.abs(r)).shift().rolling(LOOKBACK).mean().to_numpy() * np.sqrt(np.pi / 2)
    day, k = np.nonzero(np.abs(r[:, :-1]) > size * normal[:, :-1])
    return pd.DataFrame({"date": dates[day], "block": k, "move": 1e4 * r[day, k],
                         "next": 1e4 * np.sign(r[day, k]) * r[day, k + 1]})


def expiry_days(dates, symbol):
    """Nifty weekly expiry: Thursday until August 2025, Tuesday from September 2025.
    If that day is a holiday, expiry is the trading day before."""
    out, have = set(), set(dates)
    for d in pd.date_range(dates[0], dates[-1]):
        if d.weekday() == (1 if d >= pd.Timestamp("2025-09-01") else 3):
            while d not in have and d > dates[0]:
                d -= pd.Timedelta(days=1)
            out.add(d)
    return out


def summary(e, draws=4000, seed=0):
    """Mean, share that continued, and a 95% interval that resamples whole days."""
    g = e.groupby("date")["next"].agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(g), (draws, len(g)))
    m = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return {"events": len(e), "continued": (e["next"] > 0).mean(), "next move bps": e["next"].mean(),
            "low": np.quantile(m, .025), "high": np.quantile(m, .975)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    a = p.parse_args()
    rows = {}
    for s in ("NIFTY", "SENSEX", "BANKNIFTY"):
        dates, b = md.load(a.data, s)
        e = events(dates, blocks(b))
        early = e["date"] < "2024-01-01"
        rows[s, "2021-23"], rows[s, "2024-26"] = summary(e[early]), summary(e[~early])
        for name, lo, hi in (("9:15-10:15", 0, 4), ("10:15-14:15", 4, 20), ("14:15-15:15", 20, 24)):
            rows[s, "all, " + name] = summary(e[e["block"].between(lo, hi - 1)])
        if s == "NIFTY":
            x = e["date"].isin(expiry_days(dates, s))
            rows[s, "expiry days"], rows[s, "other days"] = summary(e[x]), summary(e[~x])
        for size in (1.5, 3):
            rows[s, f"all, over {size}x"] = summary(events(dates, blocks(b), size))
    print(pd.DataFrame(rows).T.round({"events": 0, "continued": 3, "next move bps": 2, "low": 2, "high": 2}).to_string())


if __name__ == "__main__":
    main()
