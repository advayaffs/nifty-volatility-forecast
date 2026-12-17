"""Extra checks on the rest-of-day result: other losses, longer test lags, fewer extreme days."""
import argparse

import numpy as np

import nifty_vol as nv
import rest_of_day as rd

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data", default="data"); folder = a.parse_args().data
    for s in ("NIFTY", "SENSEX", "BANKNIFTY"):
        o = rd.walk_forward(rd.panel(folder, s)).reset_index(drop=True)
        day = rd.losses(o).drop(columns="stop").groupby("date").mean()
        cut = 1 - day["Everything"].mean() / day["VIX only"].mean()
        lags = [round(nv.dm_test(day["Everything"], day["VIX only"], k), 2) for k in (5, 20, 60)]
        calm = day[day["VIX only"] < day["VIX only"].quantile(.99)]
        log = {m: ((np.log(o["rv"]) - np.log(o[m])) ** 2).groupby(o["date"]).mean() for m in ("VIX only", "Everything")}
        abs_ = {m: (o["rv"] ** .5 - o[m] ** .5).abs().groupby(o["date"]).mean() for m in ("VIX only", "Everything")}
        ok = o["band Everything"].notna() & o["band VIX only"].notna()
        sc = {m: (2 * o["band " + m] + 10 * (o["move"].abs() - o["band " + m]).clip(lower=0))[ok].groupby(o["date"][ok]).mean() for m in log}
        print(f"{s}: error cut {100 * cut:.1f}% | t with 5, 20, 60 lags {lags}"
              f" | without the worst 1% of days {100 * (1 - calm['Everything'].mean() / calm['VIX only'].mean()):.1f}%, t = {nv.dm_test(calm['Everything'], calm['VIX only']):.2f}"
              f" | squared log error {100 * (1 - log['Everything'].mean() / log['VIX only'].mean()):.1f}%, t = {nv.dm_test(log['Everything'], log['VIX only']):.2f}"
              f" | absolute volatility error {100 * (1 - abs_['Everything'].mean() / abs_['VIX only'].mean()):.1f}%"
              f" | band score {100 * (1 - sc['Everything'].mean() / sc['VIX only'].mean()):.1f}%, t = {nv.dm_test(sc['Everything'], sc['VIX only']):.2f}"
              f" | better on {100 * (day['Everything'] < day['VIX only']).mean():.0f}% of days")
