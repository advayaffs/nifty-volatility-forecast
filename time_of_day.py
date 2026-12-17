"""When does Nifty move, and does early volume predict the day?

Run: python time_of_day.py --data FOLDER
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import big_moves as bm
import minute_data as md


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    a = p.parse_args()
    dates, b = md.load(a.data, "NIFTY")
    r2 = bm.blocks(b) ** 2
    share = 100 * r2.sum(0) / r2.sum()
    names = [f"{(555 + 15 * k) // 60}:{(555 + 15 * k) % 60:02d}" for k in range(25)]
    print("Share of the session's variance by 15-minute block (even split = 4%)")
    print("  ".join(f"{n} {s:.1f}" for n, s in zip(names, share)))
    print(f"first 15 minutes {share[0]:.1f}% | first hour {share[:4].sum():.1f}% | last hour {share[-4:].sum():.1f}%")

    # Traded volume exists for the NIFTYBEES fund, not for the index itself.
    d = pd.concat(c[c["symbol"] == "NIFTYBEES"] for c in pd.read_csv(Path(a.data) / "extra_1m.csv",
                  chunksize=400_000, usecols=["symbol", "date", "time", "volume"]))
    size = d.groupby("date").size()
    d = d[d["date"].isin(size[size >= 360].index) & d["time"].between("09:15", "15:29")]
    total = d.groupby("date")["volume"].sum()
    print("\nNIFTYBEES: first three candles' volume as a share of the previous day's total")
    for minutes, end in ((5, "09:29"), (15, "09:59")):
        early = d[d["time"] <= end].groupby("date")["volume"].sum()
        x = (early / total.shift()).dropna()
        q = x.quantile([.1, .5, .9])
        print(f"  {minutes}-minute candles: median {100 * q[.5]:.1f}%, middle 80% of days {100 * q[.1]:.1f}% to {100 * q[.9]:.1f}%, "
              f"reached 80% on {100 * (x >= .8).mean():.1f}% of {len(x)} days; "
              f"rank correlation with the day's volume {early.corr(total, method='spearman'):.2f}")


if __name__ == "__main__":
    main()
