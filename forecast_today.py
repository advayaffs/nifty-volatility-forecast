"""Add tomorrow's forecast to ledger.csv, and score forecasts whose day has passed.

Run after the close. Type in today's Nifty open, high, low, close and the India VIX close:
    python forecast_today.py --add 2026-12-18 25700 25800 25600 25750 14.9
Then commit and push ledger.csv. Add any missed days first, oldest to newest.
Push before 9:15 am on the forecast day. The public push time is your proof.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import nifty_vol as nv

MODEL = ["d", "w", "m", "v"]
COLUMNS = ["made_from_close", "last_close", "band_pct", "scored_on", "actual_move_pct", "held"]


def next_band(d, level=0.8, window=500):
    """80% band, in %, for the next close-to-close move."""
    blank = pd.DataFrame(d.iloc[[-1]].to_numpy(), columns=d.columns, index=[d.index[-1] + pd.Timedelta(days=1)])
    f = nv.features(pd.concat([d, blank]))                # the blank row only supplies lagged features
    past, nxt = f.iloc[:-1], f.iloc[[-1]]
    out = nv.walk_forward(past)
    z = (out["ret"].abs() / np.sqrt(out["HAR + VIX"])).tail(window)
    variance = nv.forecast_row(past, nxt, MODEL)[0]
    return 100 * z.quantile(level) * np.sqrt(variance)


def score(ledger, d):
    for i, row in ledger[ledger["scored_on"].isna()].iterrows():
        later = d[d.index > pd.Timestamp(row["made_from_close"])]
        if len(later):
            move = 100 * abs(np.log(later["Close"].iloc[0] / row["last_close"]))
            ledger.loc[i, ["scored_on", "actual_move_pct", "held"]] = [
                str(later.index[0].date()), round(move, 3), "yes" if move <= row["band_pct"] else "no"]
    return ledger


def add_day(folder, day, o, h, l, c, vix):
    """Append one trading day to both price files."""
    for name, values in (("nifty50.csv", (o, h, l, c)), ("indiavix.csv", (vix,) * 4)):
        path = Path(folder) / name
        t = pd.read_csv(path)
        if day <= t["Date"].iloc[-1]:
            raise SystemExit(f"{day} is not after the last saved day, {t['Date'].iloc[-1]}")
        t.loc[len(t), ["Date", "Open", "High", "Low", "Close"]] = [day, *map(float, values)]
        t.to_csv(path, index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--ledger", default="ledger.csv")
    p.add_argument("--add", nargs=6, metavar=("DATE", "OPEN", "HIGH", "LOW", "CLOSE", "VIX"))
    a = p.parse_args()
    if a.add:
        add_day(a.data, *a.add)
    d, path = nv.load(a.data), Path(a.ledger)
    ledger = pd.read_csv(path, dtype={"scored_on": object, "held": object}) if path.exists() else pd.DataFrame(columns=COLUMNS).astype({"scored_on": object, "held": object})
    ledger = score(ledger, d)
    today = str(d.index[-1].date())
    if today in set(ledger["made_from_close"]):
        print("Already forecast from", today)
    else:
        band = round(next_band(d), 2)
        ledger.loc[len(ledger)] = [today, d["Close"].iloc[-1], band, None, np.nan, None]
        print(f"From the {today} close: 80% chance Nifty's next close is within ±{band}%")
    ledger.to_csv(path, index=False)


if __name__ == "__main__":
    main()
