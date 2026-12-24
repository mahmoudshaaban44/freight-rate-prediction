"""Figures for the report. Run after ablations.py, validate.py and predict.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight import DATA, ROOT, build_features, daily_market, flag_corrupt_rates, load, structural_pipeline

OUT = ROOT / "outputs"
BLUE, GREY, INK, MUTED = "#2a78d6", "#a5a49f", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titlesize": 11})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def quote_signal():
    corr = pd.read_csv(OUT / "quote_signal_corr.csv", index_col=0)["corr"]
    labels = pd.to_datetime(corr.index.astype(str), format="%m").strftime("%b")
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    ax.bar(labels, corr, width=0.6, color=[BLUE if m <= 10 else GREY for m in corr.index])
    for i, value in enumerate(corr):
        if abs(value) < 0.1:
            ax.text(i, 0.06, "≈ 0", ha="center", color=INK)
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.axvline(9.5, color=GREY, lw=1, ls=":")
    ax.text(10.5, 0.8, "Nov–Dec:\nvs predicted\nrates", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.set(ylim=(-1.1, 1.1), ylabel="Rank correlation", title="quote_signal vs $/mile, by month")
    save(fig, "fig_quote_signal.png")


def time_structure():
    data = load("train_test.csv")
    data = data[~flag_corrupt_rates(data)]
    X = build_features(data, daily_market(data))
    pipe = structural_pipeline().fit(X, np.log(data["posted_rate"]))
    # Hold trend and ramp at zero, so what is left over is their combined effect per day
    level = np.log(data["posted_rate"]) - pipe.predict(X.assign(trend=0.0, quarter_end_ramp=0.0))
    daily = 100 * level.groupby(data["date"]).mean()
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    ax.plot(daily.index, daily, color=BLUE, lw=2)
    for day in ("2025-04-01", "2025-07-01", "2025-10-01"):
        ax.axvline(pd.Timestamp(day), color=GREY, lw=1, ls=":")
    ax.text(pd.Timestamp("2025-04-03"), daily.max(), "dotted lines = new quarter", va="top", fontsize=8.5, color=MUTED)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set(ylabel="Effect on rate (%)", title="Price level by day, after load and market effects")
    save(fig, "fig_time.png")


def december():
    dec = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    ax.plot(dec["date"], dec["predicted_rate"], color=BLUE, lw=2)
    for i in (0, len(dec) - 1):
        ax.annotate(f"${dec['predicted_rate'][i]:,.0f}", (dec["date"][i], dec["predicted_rate"][i]),
                    xytext=(0, 7 if i else -15), textcoords="offset points", ha="center", color=INK)
    ax.margins(y=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set(ylabel="Predicted rate ($)", title="Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb")
    save(fig, "december_preview.png")


if __name__ == "__main__":
    quote_signal()
    time_structure()
    december()
