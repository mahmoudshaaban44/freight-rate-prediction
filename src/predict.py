"""Train on all development data and write both submission files."""
from __future__ import annotations

import pandas as pd

from freight import DATA, ROOT, RateModel, build_features, daily_market, flag_corrupt_rates, load


def main() -> None:
    train, val = load("train_test.csv"), load("validation.csv")
    december = load("december_chart_inputs.csv")
    market = daily_market(train, val)

    train = train[~flag_corrupt_rates(train)]
    model = RateModel().fit(build_features(train, market), train["posted_rate"])

    val["predicted_rate"] = model.predict(build_features(val, market)).round(2)
    template = pd.read_csv(DATA / "validation_predictions_template.csv")[["load_id"]]
    out = template.merge(val[["load_id", "predicted_rate"]], on="load_id", validate="1:1")
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    # The chart file has no coordinates or market_index: look up the cities, and let
    # build_features fill market_index with that day's average.
    coords = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    full = december.copy()
    for side in ("pickup", "delivery"):
        full[f"{side}_lat"] = full[side].map(coords["pickup_lat"])
        full[f"{side}_lon"] = full[side].map(coords["pickup_lon"])
    original = pd.read_csv(DATA / "december_chart_inputs.csv")
    original["predicted_rate"] = model.predict(build_features(full, market)).round(2)
    original.to_csv(DATA / "december_chart_inputs.csv", index=False)

    print(out["predicted_rate"].describe().round(2).to_string())
    print(original[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
