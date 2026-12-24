"""Two checks quoted in the report: the quote_signal trap and the quarter-end ramp."""
from __future__ import annotations

import numpy as np
import pandas as pd

from freight import ROOT, SEED, RateModel, build_features, daily_market, flag_corrupt_rates, load
from validate import FOLDS, boosted, metrics


def main() -> None:
    data = load("train_test.csv")
    market = daily_market(data)
    data = data[~flag_corrupt_rates(data)]
    X = build_features(data, market)
    rows = {}

    # 1. quote_signal under a random 80/20 split versus a forward split (train to Aug, test Sep-Oct)
    random_test = pd.Series(np.random.default_rng(SEED).random(len(data)) < 0.2, data.index)
    forward_test = data["date"] >= FOLDS[-1][0]
    for split, mask in {"random split": random_test, "forward split": forward_test}.items():
        for flag in (True, False):
            p = boosted(data[~mask], data[mask], X[~mask], X[mask], quote_signal=flag)
            rows[f"LightGBM {'with' if flag else 'without'} quote_signal, {split}"] = metrics(data.loc[mask, "posted_rate"], p)

    # 2. quarter-end ramp on September, a quarter-end month like December
    train, sept = data["date"] < "2025-09-01", data["date"].dt.month == 9
    for label, frame in {"with": X, "without": X.assign(quarter_end_ramp=0.0)}.items():
        p = RateModel().fit(frame[train], data.loc[train, "posted_rate"]).predict(frame[sept])
        rows[f"Final model {label} ramp, September"] = metrics(data.loc[sept, "posted_rate"], p)

    table = pd.DataFrame(rows).T.round(2)
    print(table.to_string())
    table.to_csv(ROOT / "outputs" / "ablations.csv")

    # 3. Rank correlation of quote_signal with $/mile, or predicted $/mile where labels are hidden
    model = RateModel().fit(X, data["posted_rate"])
    val = load("validation.csv")
    val["rate"] = model.predict(build_features(val, daily_market(val)))
    both = pd.concat([data.assign(rate=data["posted_rate"]), val])
    both["rpm"] = both["rate"] / both["distance"]
    corr = both.groupby(both["date"].dt.month)[["quote_signal", "rpm"]].apply(
        lambda g: g.corr(method="spearman").iloc[0, 1])
    corr.round(3).rename("corr").to_csv(ROOT / "outputs" / "quote_signal_corr.csv")
    print(corr.round(3).to_string())


if __name__ == "__main__":
    main()
