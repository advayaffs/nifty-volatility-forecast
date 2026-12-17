import numpy as np
import pandas as pd
import pytest

import forecast_today as ft
import nifty_vol as nv


@pytest.fixture(scope="module")
def prices():
    """Simulated prices, so the tests need no download."""
    rng = np.random.default_rng(0)
    n, steps = 1100, 60
    vol = np.exp(np.cumsum(rng.normal(0, .05, n)) * .3) * .01
    path = np.cumsum(rng.normal(0, 1, (n, steps)) * (vol / steps ** .5)[:, None], axis=1)
    start = np.concatenate([[0], np.cumsum(path[:-1, -1])])
    full = np.column_stack([np.zeros(n), path]) + start[:, None]
    p = 10000 * np.exp(full)
    return pd.DataFrame({"Open": p[:, 0], "High": p.max(1), "Low": p.min(1), "Close": p[:, -1],
                         "VIX": vol * 252 ** .5 * 100 * 1.1}, index=pd.bdate_range("2015-01-01", periods=n))


def test_future_prices_never_change_past_forecasts(prices):
    cut = 1000
    changed = prices.copy()
    changed.iloc[cut:] *= 1.5
    a, b = (nv.walk_forward(nv.features(x))[nv.MODELS] for x in (prices, changed))
    day = prices.index[cut]                               # day `cut` itself must also match
    pd.testing.assert_frame_equal(a.loc[:day], b.loc[:day])


def test_variance_estimate_recovers_known_variance():
    # A fine price grid is needed: coarse ones miss the true high and low.
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.normal(0, .01 / 2000 ** .5, (3000, 2000)), axis=1)
    p = 10000 * np.exp(np.column_stack([np.zeros(3000), path]))
    d = pd.DataFrame({"Open": p[:, 0], "High": p.max(1), "Low": p.min(1), "Close": p[:, -1]})
    overnight = np.log(d.Open / d.Close.shift()) ** 2
    assert (nv.daily_variance(d) - overnight).mean() == pytest.approx(1e-4, rel=.08)


def test_qlike_is_lowest_at_the_truth():
    rng = np.random.default_rng(1)
    actual = rng.chisquare(5, 200_000) / 5
    assert nv.qlike(actual, 1).mean() < min(nv.qlike(actual, .8).mean(), nv.qlike(actual, 1.2).mean())


def test_dm_test_sign_and_size():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 2000), rng.normal(.3, 1, 2000)
    assert nv.dm_test(a, b) < -5


def test_live_band_matches_backtest_method(prices):
    """The live forecaster must agree with the walk-forward model on a refit day."""
    f = nv.features(prices)
    i = nv.FIRST_TRAIN + 10 * nv.REFIT
    history = prices.loc[:f.index[i - 1]]
    live = ft.next_band(history, window=200)
    out = nv.walk_forward(f.iloc[:i + 1])
    z = (out["ret"].abs() / np.sqrt(out["HAR + VIX"])).iloc[:-1].tail(200)
    assert live == pytest.approx(100 * z.quantile(.8) * np.sqrt(out["HAR + VIX"].iloc[-1]), rel=1e-9)


def test_ledger_scores_once(prices):
    led = pd.DataFrame([[str(prices.index[-2].date()), prices.Close.iloc[-2], 99.0, None, np.nan, None]], columns=ft.COLUMNS).astype({"scored_on": object, "held": object})
    assert ft.score(led, prices)["held"].iloc[0] == "yes"
