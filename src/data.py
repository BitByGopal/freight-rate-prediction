"""Load and clean the freight data, and make the time-based split."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
OUTLIER_LIMIT = 0.5  # log scale: rate is >1.65x or <0.61x what is expected


def load(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def clean_features(df):
    """Fixes that use only input columns, so they are safe on any file."""
    df = df.copy()

    # Negative weights have normal sizes (5,000-47,500 lb), so treat as sign errors.
    df["weight_was_negative"] = (df["weight"] < 0).astype(int)
    df["weight_was_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].abs()
    df["weight"] = df["weight"].fillna(df["weight"].median())

    # market_index is nearly the same for all loads on a day: use that day's median.
    daily = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(daily)
    return df


def simple_design(df):
    """Inputs for a small linear model of log(rate)."""
    log_d = np.log(df["distance"])
    return np.column_stack([
        np.ones(len(df)), log_d, log_d**2,
        df["equipment"] == "Reefer", df["equipment"] == "Flatbed",
    ]).astype(float)


def flag_bad_rates(df):
    """True where posted_rate is far from what distance + equipment suggest.

    Uses posted_rate, so only use it to drop TRAINING rows.
    """
    X, y = simple_design(df), np.log(df["posted_rate"].to_numpy())
    keep = np.ones(len(df), dtype=bool)
    for _ in range(3):  # refit without outliers so they don't bend the line
        coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        resid = y - X @ coef
        keep = np.abs(resid - np.median(resid)) < OUTLIER_LIMIT
    return ~keep


def time_split(df, test_start, test_end=None):
    """Train on everything before test_start, test on what comes after."""
    train = df[df["date"] < test_start]
    test = df[df["date"] >= test_start]
    if test_end is not None:
        test = test[test["date"] < test_end]
    return train.copy(), test.copy()
