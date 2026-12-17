"""Writes docs/index.html: a replay of real out-of-sample forecasts for Nifty."""
import argparse
import json
from pathlib import Path

import numpy as np

import minute_data as md
import rest_of_day as rd


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", default="data"); folder = a.parse_args().data
    dates, b = md.load(folder, "NIFTY")
    price = np.concatenate([b[:, :1, 0], b[:, 14::15, 3]], axis=1)             # open, then every 15 minutes
    path = {d: 100 * np.log(p / p[0]) for d, p in zip(dates, price)}
    every = rd.walk_forward(rd.panel(folder, "NIFTY"))
    o = every.dropna()                                    # days that also have a band
    l = rd.losses(o)
    full = o.groupby("date").size()
    days = full[full == len(rd.STOPS)].index
    wild = l[l["date"].isin(days)].groupby("date")["VIX only"].mean().nlargest(10).index
    pick = sorted(set(days[-30:]) | set(wild))
    data = [{"d": f"{d:%d %b %Y}", "w": int(d in set(wild)), "p": [round(float(x), 3) for x in path[d]],
             "a": [round(100 * float(x), 3) for x in g["band Everything"]], "v": [round(100 * float(x), 3) for x in g["band VIX only"]]}
            for d, g in o[o["date"].isin(pick)].sort_values(["date", "stop"]).groupby("date")]
    t = rd.losses(every).groupby("stop")[["VIX only", "Everything"]].mean()
    bars = [[rd.clock(s), round(float(100 * (1 - r["Everything"] / r["VIX only"])), 1)] for s, r in t.iterrows()]
    html = Path("page.html").read_text().replace("/*DATA*/", json.dumps({"days": data, "bars": bars}, separators=(",", ":")))
    Path("docs").mkdir(exist_ok=True)
    Path("docs/index.html").write_text(html)
    print(len(data), "days,", len(html) // 1000, "KB", bars)


if __name__ == "__main__":
    main()
