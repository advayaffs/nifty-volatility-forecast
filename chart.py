"""Draws forecast_error.png from a fresh run."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nifty_vol as nv

if __name__ == "__main__":
    loss, _ = nv.report(nv.walk_forward(nv.features(nv.load("data"))))
    m = loss.mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
    bars = ax.barh(m.index, m, color=["#1f5fa8" if i == "HAR + VIX" else "#b9c3cc" for i in m.index])
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set(title="Past volatility plus India VIX gave the lowest forecast error", xlabel=f"Average QLIKE loss over {len(loss):,} days (lower is better)", xlim=(0, .5))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    fig.savefig("forecast_error.png")
