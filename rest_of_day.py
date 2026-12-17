"""How much will the index still move before today's close?

Every 15 minutes from 9:30 to 15:00, forecast the variance left in the session using
only what is known at that minute. This is the number that matters most when pricing
an option that expires today. Models and settings were fixed before the first run.

Run: python rest_of_day.py --data FOLDER
"""
import argparse

import numpy as np
import pandas as pd

import big_moves as bm
import minute_data as md
import nifty_vol as nv

FIRST_TRAIN, REFIT, WINDOW = 500, 21, 250
STOPS = list(range(15, 346, 15))                          # minutes since 9:15: 9:30 ... 15:00
PAST, TODAY, VIX = ["d", "w", "m"], ["sofar", "recent", "night"], ["vix"]
SETS = {"VIX only": VIX, "Past days": PAST, "Past days + VIX": PAST + VIX,
        "Today so far": TODAY, "Everything": PAST + TODAY + VIX}


def clock(stop):
    return f"{(555 + stop) // 60}:{(555 + stop) % 60:02d}"


def panel(folder, symbol):
    """One row per day and checkpoint: features known then, and what happened after."""
    dates, b = md.load(folder, symbol)
    vdates, v = md.load(folder, "INDIA_VIX")
    both = dates.intersection(vdates)
    b, v = b[dates.get_indexer(both)], v[vdates.get_indexer(both)]
    price = np.log(np.concatenate([b[:, :1, 0], b[:, :, 3]], axis=1))          # minute 0 ... 375
    r2 = np.diff(price, axis=1) ** 2
    night = np.r_[np.nan, np.log(b[1:, 0, 0] / b[:-1, -1, 3]) ** 2]
    day = pd.Series(r2.sum(1) + np.nan_to_num(night))
    tiny = 1e-9                                           # avoids log(0) on a flat stretch
    past = {k: np.log(day.shift().rolling(n).mean()).to_numpy() for k, n in (("d", 1), ("w", 5), ("m", 22))}
    rows = []
    for s in STOPS:
        rows.append(pd.DataFrame({"date": both, "stop": s, **past, "night": np.log(night + tiny),
            "sofar": np.log(r2[:, :s].sum(1) + tiny), "recent": np.log(r2[:, max(0, s - 30):s].sum(1) + tiny),
            "vix": 2 * np.log(v[:, s - 1, 3]),            # last completed minute
            "rv": r2[:, s:].sum(1), "move": price[:, -1] - price[:, s]}))
    return pd.concat(rows).dropna()


def walk_forward(p):
    """A separate regression for each time of day, refitted every 21 days."""
    out = []
    for s, f in p.groupby("stop"):
        f = f.sort_values("date").reset_index(drop=True)
        o = f.iloc[FIRST_TRAIN:][["date", "stop", "rv", "move"]].copy()
        for name, cols in SETS.items():
            o[name] = np.concatenate([nv.forecast_row(f.iloc[:i], f.iloc[i:i + REFIT], cols)
                                      for i in range(FIRST_TRAIN, len(f), REFIT)])
            z = o["move"].abs() / np.sqrt(o[name])
            o["band " + name] = z.shift().rolling(WINDOW).quantile(.8) * np.sqrt(o[name])
        out.append(o)
    return pd.concat(out)


def losses(o):
    return pd.DataFrame({m: nv.qlike(o["rv"], o[m]) for m in SETS}).assign(date=o["date"].to_numpy(), stop=o["stop"].to_numpy())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", default="data")
    folder = a.parse_args().data
    for symbol in ("NIFTY", "SENSEX", "BANKNIFTY"):
        o = walk_forward(panel(folder, symbol)).reset_index(drop=True)
        l = losses(o)
        daily = l.drop(columns="stop").groupby("date").mean()                  # one number per day, then test
        print(f"\n{symbol}: {len(o):,} forecasts on {o['date'].nunique()} days, {o['date'].min():%d %b %Y} to {o['date'].max():%d %b %Y}")
        table = pd.DataFrame({"QLIKE": daily.mean()})
        table["t vs Everything"] = [np.nan if m == "Everything" else nv.dm_test(daily["Everything"], daily[m]) for m in SETS]
        for m in SETS:
            ok = o["band " + m].notna()
            w, x = o.loc[ok, "band " + m], o.loc[ok, "move"].abs()
            table.loc[m, "80% band held"] = (x <= w).mean()
            table.loc[m, "interval score bps"] = 1e4 * (2 * w + 10 * (x - w).clip(lower=0)).mean()
        print(table.round(4).to_string())
        if symbol == "NIFTY":
            t = l.groupby("stop")[list(SETS)].mean()
            t.index = [clock(s) for s in t.index]
            ok = o["band Everything"].notna()
            held = (o["move"].abs() <= o["band Everything"])[ok].groupby(o["stop"][ok]).mean()
            t["band held"] = held.to_numpy()
            print("\nBy time of day\n" + t.round(3).to_string())
            exp = l["date"].isin(bm.expiry_days(pd.DatetimeIndex(sorted(o["date"].unique())), symbol))
            for name, x in (("expiry days", l[exp]), ("other days", l[~exp])):
                g = x.drop(columns="stop").groupby("date").mean()
                print(f"{name}: {len(g)} days, VIX only {g['VIX only'].mean():.4f}, Everything {g['Everything'].mean():.4f}, t = {nv.dm_test(g['Everything'], g['VIX only'], 5):.2f}")
            year = l.groupby(l["date"].dt.year)[list(SETS)].mean()
            print("\nBy year\n" + year.round(3).to_string())


if __name__ == "__main__":
    main()
