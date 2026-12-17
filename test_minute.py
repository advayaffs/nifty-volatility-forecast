"""Tests for the 1-minute studies. They use simulated prices, so no data is needed."""
import numpy as np
import pandas as pd
import pytest

import big_moves as bm
import minute_data as md


def simulate(days, vol=.01, seed=0):
    rng = np.random.default_rng(seed)
    path = np.cumsum(rng.normal(0, vol / 375 ** .5, (days, 375)), axis=1)
    close = 20000 * np.exp(path)
    first = np.column_stack([np.full(days, 20000.), close[:, :-1]])
    bars = np.stack([first, np.maximum(first, close), np.minimum(first, close), close], axis=2)
    return pd.bdate_range("2021-01-01", periods=days), bars


def test_realised_variance_recovers_the_truth():
    _, b = simulate(2000)
    assert md.realised_variance(b).mean() == pytest.approx(1e-4, rel=.02)


def test_blocks_add_up_to_the_session_return():
    _, b = simulate(50)
    assert np.allclose(bm.blocks(b).sum(1), np.log(b[:, -1, 3] / b[:, 0, 0]))


def test_random_prices_show_no_continuation():
    d, b = simulate(1400)
    s = bm.summary(bm.events(d, bm.blocks(b)))
    assert s["low"] < 0 < s["high"] and abs(s["continued"] - .5) < .04


def test_built_in_continuation_is_found():
    d, b = simulate(1400)
    r = bm.blocks(b)
    r[:, 1:] += .3 * r[:, :-1]
    assert bm.summary(bm.events(d, r))["low"] > 0


def test_events_use_only_the_past():
    d, b = simulate(300)
    r = bm.blocks(b)
    later = r.copy()
    later[200:] *= 5
    a, c = bm.events(d, r), bm.events(d, later)
    pd.testing.assert_frame_equal(a[a.date < d[200]], c[c.date < d[200]])


def test_expiry_moves_back_over_holidays():
    d = pd.bdate_range("2025-08-18", "2025-09-12").drop(pd.Timestamp("2025-08-21"))
    e = bm.expiry_days(d, "NIFTY")
    assert pd.Timestamp("2025-08-20") in e and pd.Timestamp("2025-08-28") in e     # Wednesday, then Thursday
    assert pd.Timestamp("2025-09-02") in e and pd.Timestamp("2025-09-04") not in e # Tuesday from September
