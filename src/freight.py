"""Cleaning, features and models for freight-rate prediction."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EPOCH = pd.Timestamp("2025-01-01")
RAMP_DAYS = 40  # rates climb over roughly the last 40 days of each quarter
SEED = 42

DIST_BINS = [0, 100, 150, 200, 300, 500, 800, 1200, 1800, 2500, np.inf]
SPLINES = ["log_distance", "weight"]
LINEAR = ["market_index", "trend", "quarter_end_ramp", "inv_distance",
          "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
CATEGORICAL = ["equipment", "pickup", "delivery"]
# The residual booster only sees load attributes, never time: trees cannot extrapolate dates.
GBM_STATIC = ["log_distance", "weight", "pickup_lat", "pickup_lon",
              "delivery_lat", "delivery_lon", "equipment_code"]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


# --------------------------------------------------------------------------- cleaning
def flag_corrupt_rates(df: pd.DataFrame) -> pd.Series:
    """True where posted_rate is >1.7x or <1/1.7x the median $/mile of similar loads.

    Normal loads sit within about 30% of that median and corrupted ones are off by more
    than 2x, so the exact cut-off is not sensitive.
    """
    rpm = df["posted_rate"] / df["distance"]
    group = [df["equipment"], pd.cut(df["distance"], DIST_BINS)]
    typical = rpm.groupby(group, observed=True).transform("median")
    return np.abs(np.log(rpm / typical)) > np.log(1.7)


def daily_market(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per day. Uses features only, never the target."""
    both = pd.concat([f[["date", "market_index"]] for f in frames])
    return both.groupby("date")["market_index"].mean()


def build_features(df: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["log_distance"] = np.log(df["distance"])
    out["inv_distance"] = 100 / df["distance"]
    # Negative weights are sign errors: |weight| prices exactly like a normal load.
    out["weight"] = df["weight"].abs().fillna(31_400) / 1_000
    index = df["market_index"] if "market_index" in df else pd.Series(np.nan, df.index)
    out["market_index"] = index.fillna(df["date"].map(market))
    out["trend"] = (df["date"] - EPOCH).dt.days / 365
    quarter_end = df["date"] + pd.offsets.QuarterEnd(0)
    days_left = (quarter_end - df["date"]).dt.days
    out["quarter_end_ramp"] = np.clip(1 - days_left / RAMP_DAYS, 0, 1) ** 2
    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        out[col] = df[col]
    for col in CATEGORICAL:
        out[col] = df[col].astype(str)
    out["equipment_code"] = df["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2})
    return out


# --------------------------------------------------------------------------- models
def structural_pipeline(alpha: float = 1.0):
    """Additive model of log(rate): every term is a percentage effect on price."""
    return make_pipeline(
        ColumnTransformer([
            ("spline", SplineTransformer(n_knots=8, degree=3, extrapolation="linear"), SPLINES),
            ("linear", StandardScaler(), LINEAR),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]),
        Ridge(alpha=alpha),
    )


class RateModel:
    """Structural log-linear model plus an optional small booster on its residuals."""

    def __init__(self, use_gbm: bool = True):
        self.use_gbm = use_gbm

    def fit(self, X: pd.DataFrame, rate: pd.Series) -> "RateModel":
        y = np.log(rate)
        self.linear = structural_pipeline().fit(X, y)
        if self.use_gbm:
            residual = y - self.linear.predict(X)
            self.gbm = lgb.LGBMRegressor(
                n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10,
                random_state=SEED, n_jobs=2, verbose=-1, deterministic=True,
                force_row_wise=True,
            ).fit(X[GBM_STATIC], residual)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        log_rate = self.linear.predict(X)
        if self.use_gbm:
            log_rate = log_rate + self.gbm.predict(X[GBM_STATIC])
        return np.exp(log_rate)
