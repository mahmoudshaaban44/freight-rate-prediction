"""Forward-in-time validation with simulated unseen cities, comparing candidate models."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from freight import (DIST_BINS, GBM_STATIC, ROOT, SEED, RateModel, build_features,
                     daily_market, flag_corrupt_rates, load)

# Each fold trains on the past and tests on the next two months, like Nov-Dec.
FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]
N_HIDDEN_CITIES = 8  # validation.csv contains 8 cities that never appear in training


def baseline(train, test, **_):
    """Median $/mile per equipment type and distance band."""
    def key(d):
        return pd.MultiIndex.from_arrays([d["equipment"], pd.cut(d["distance"], DIST_BINS)])
    med = (train["posted_rate"] / train["distance"]).groupby(key(train)).median()
    return med.reindex(key(test)).to_numpy() * test["distance"].to_numpy()


def boosted(train, test, X, Xt, quote_signal):
    """Plain LightGBM on log(rate), optionally with quote_signal."""
    cols = GBM_STATIC + ["market_index", "trend", "quarter_end_ramp"]
    A, B = X[cols].copy(), Xt[cols].copy()
    if quote_signal:
        A["quote_signal"], B["quote_signal"] = train["quote_signal"], test["quote_signal"]
    model = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=63,
                              min_child_samples=40, random_state=SEED, n_jobs=2, verbose=-1,
                              deterministic=True, force_row_wise=True)
    return np.exp(model.fit(A, np.log(train["posted_rate"])).predict(B))


CANDIDATES = {
    "Baseline: median $/mile": baseline,
    "LightGBM + quote_signal": lambda **k: boosted(**k, quote_signal=True),
    "LightGBM, no quote_signal": lambda **k: boosted(**k, quote_signal=False),
    "Structural": lambda train, test, X, Xt: RateModel(False).fit(X, train["posted_rate"]).predict(Xt),
    "Structural + residual GBM": lambda train, test, X, Xt: RateModel(True).fit(X, train["posted_rate"]).predict(Xt),
}


def metrics(y, p) -> dict:
    e = p - y
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE%": 100 * (e.abs() / y).mean(), "bias%": 100 * np.log(p / y).mean()}


def main() -> None:
    data = load("train_test.csv")
    market = daily_market(data)
    cities = np.sort(data["pickup"].unique())
    rng = np.random.default_rng(SEED)
    preds = []
    for start, end in FOLDS:
        hidden = rng.choice(cities, N_HIDDEN_CITIES, replace=False)
        touches_hidden = data["pickup"].isin(hidden) | data["delivery"].isin(hidden)
        train = data[(data["date"] < start) & ~touches_hidden]
        train = train[~flag_corrupt_rates(train)]  # learned from the training fold only
        test = data[(data["date"] >= start) & (data["date"] < end)]
        X, Xt = build_features(train, market), build_features(test, market)
        for name, fn in CANDIDATES.items():
            preds.append(pd.DataFrame({
                "model": name, "fold": f"{start[:7]} +2m", "actual": test["posted_rate"],
                "pred": fn(train=train, test=test, X=X, Xt=Xt),
                "corrupt": flag_corrupt_rates(test), "unseen_city": touches_hidden[test.index]}))
    preds = pd.concat(preds)
    clean = preds[~preds["corrupt"]]

    def table(frame, by):
        rows = {k: metrics(g["actual"], g["pred"]) for k, g in frame.groupby(by, sort=False)}
        return pd.DataFrame(rows).T.round(2)

    results = {"overall_clean": table(clean, "model"), "overall_all_rows": table(preds, "model"),
               "by_fold_clean": table(clean, ["model", "fold"]),
               "by_city_clean": table(clean, ["model", "unseen_city"])}
    (ROOT / "outputs").mkdir(exist_ok=True)
    for name, res in results.items():
        print(f"\n=== {name} ===\n{res.to_string()}")
        res.to_csv(ROOT / "outputs" / f"cv_{name}.csv")


if __name__ == "__main__":
    main()
