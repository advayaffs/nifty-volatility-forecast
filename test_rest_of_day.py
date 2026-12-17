"""Tests for the rest-of-day forecaster, on simulated minute bars."""
import numpy as np
import pandas as pd
import pytest

import minute_data as md
import rest_of_day as rd
from test_minute import simulate


def install(monkeypatch, index, vix):
    monkeypatch.setattr(md, "load", lambda folder, s: vix if s == "INDIA_VIX" else index)


@pytest.fixture(scope="module")
def market():
    days = 620
    d, b = simulate(days, seed=3)
    _, v = simulate(days, seed=4)
    return d, b, v / 20000 * 15


def test_later_prices_never_change_earlier_forecasts(market, monkeypatch):
    d, b, v = market
    day, minute = 560, 150                                # change everything after 11:45 on day 560
    b2, v2 = b.copy(), v.copy()
    for x in (b2, v2):
        x[day, minute:] *= np.linspace(1, 1.2, 375 - minute)[:, None]
        x[day + 1:] *= 1.3
    install(monkeypatch, (d, b), (d, v)); a = rd.walk_forward(rd.panel("", "NIFTY"))
    install(monkeypatch, (d, b2), (d, v2)); c = rd.walk_forward(rd.panel("", "NIFTY"))
    cols = ["date", "stop"] + [k + m for m in rd.SETS for k in ("", "band ")]
    known = lambda x: x[(x.date < d[day]) | ((x.date == d[day]) & (x.stop <= minute))][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(known(a), known(c))
    assert len(known(a)) > 0


def test_target_and_past_add_up(market, monkeypatch):
    d, b, v = market
    install(monkeypatch, (d, b), (d, v))
    p = rd.panel("", "NIFTY")
    price = np.log(np.concatenate([b[:, :1, 0], b[:, :, 3]], axis=1))
    whole = pd.Series((np.diff(price, axis=1) ** 2).sum(1), d)
    assert np.allclose(np.exp(p["sofar"]) + p["rv"], p["date"].map(whole), rtol=1e-4)


def test_bands_hold_about_80_percent(market, monkeypatch):
    d, b, v = market
    install(monkeypatch, (d, b), (d, v))
    monkeypatch.setattr(rd, "FIRST_TRAIN", 200); monkeypatch.setattr(rd, "WINDOW", 150)
    o = rd.walk_forward(rd.panel("", "NIFTY")).dropna()
    assert (o["move"].abs() <= o["band Everything"]).mean() == pytest.approx(.8, abs=.05)
