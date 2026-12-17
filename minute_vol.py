"""Does 1-minute data improve the next-day volatility forecast?

Run: python minute_vol.py --data FOLDER      (needs the 1-minute files, which are not published)
"""
import argparse

import numpy as np
import pandas as pd

import minute_data as md
import nifty_vol as nv

FIRST_TRAIN, REFIT = 500, 21
SETS = {"Rescaled VIX": ["v"], "Range": ["rd", "rw", "rm"], "1-minute": ["md", "mw", "mm"],
        "Range + VIX": ["rd", "rw", "rm", "v"], "1-minute + VIX": ["md", "mw", "mm", "v"]}


def features(folder, symbol):
    dates, b = md.load(folder, symbol)
    vdates, v = md.load(folder, "INDIA_VIX")
    d = pd.DataFrame({"Open": b[:, 0, 0], "High": b[:, :, 1].max(1), "Low": b[:, :, 2].min(1), "Close": b[:, -1, 3],
                      "rv": md.realised_variance(b)}, index=dates)
    d["vix"] = pd.Series(v[:, -1, 3], vdates)
    d = d.dropna()
    night = np.log(d.Open / d.Close.shift()) ** 2
    d["range"], d["rv"] = nv.daily_variance(d), d["rv"] + night
    for col, letter in (("range", "r"), ("rv", "m")):
        for n, k in ((1, "d"), (5, "w"), (22, "m")):
            d[letter + k] = np.log(d[col].shift().rolling(n).mean())
    d["v"] = 2 * np.log(d["vix"].shift())
    return d.dropna()


def walk_forward(f):
    out = f.iloc[FIRST_TRAIN:][["rv"]].copy()
    for name, cols in SETS.items():
        out[name] = np.concatenate([nv.forecast_row(f.iloc[:i], f.iloc[i:i + REFIT], cols)
                                    for i in range(FIRST_TRAIN, len(f), REFIT)])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    a = p.parse_args()
    for symbol in ("NIFTY", "SENSEX", "BANKNIFTY"):
        f = features(a.data, symbol)
        out = walk_forward(f)
        loss = pd.DataFrame({m: nv.qlike(out["rv"], out[m]) for m in SETS})
        best = loss["1-minute + VIX"]
        t = {m: "" if m == "1-minute + VIX" else round(nv.dm_test(best, loss[m]), 2) for m in SETS}
        print(f"\n{symbol}: {len(f)} usable days, {len(out)} out of sample, {out.index[0]:%d %b %Y} to {out.index[-1]:%d %b %Y}")
        print(pd.DataFrame({"QLIKE": loss.mean().round(4), "t of 1-minute + VIX": pd.Series(t)}).to_string())
        print("1-minute vs range, no VIX: t =", round(nv.dm_test(loss["1-minute"], loss["Range"]), 2))


if __name__ == "__main__":
    main()
