"""Main model. It predicts log(rate per mile) in three simple layers.

1. Linear part:   distance, equipment, weight, location, market, time trend, quarter-end.
                  A straight line can continue into Nov-Dec; tree models cannot.
2. Boosted trees: learn what the linear part missed about the load and location.
3. Lane average:  small correction for pickup -> delivery pairs seen in training.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
TREE_FEATURES = ["log_distance", "is_reefer", "is_flatbed", "weight"] + GEO
QUARTER_END_DAYS = 30  # rates climb over about the last 30 days of each quarter
LANE_SHRINK = 5        # lanes with few loads get only a small correction


def add_features(df):
    df = df.copy()
    df["log_distance"] = np.log(df["distance"])
    df["is_reefer"] = (df["equipment"] == "Reefer").astype(float)
    df["is_flatbed"] = (df["equipment"] == "Flatbed").astype(float)
    df["lane"] = df["pickup"] + " > " + df["delivery"]
    days_left = ((df["date"] + pd.offsets.QuarterEnd(0)) - df["date"]).dt.days
    df["quarter_end"] = (1 - days_left / QUARTER_END_DAYS).clip(lower=0)  # 0 -> 1
    df["trend"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days / 365
    return df


def linear_inputs(df):
    d = df["log_distance"]
    cols = [np.ones(len(df)), d, d**2, d**3,
            df["is_reefer"], df["is_flatbed"], df["is_reefer"] * d, df["is_flatbed"] * d,
            df["weight"] / 10_000]
    for c in GEO:
        cols += [df[c] / 10, (df[c] / 10) ** 2]
    cols += [(df["date"].dt.dayofweek == day).astype(float) for day in range(1, 7)]
    cols += [df["market_index"], df["trend"], df["quarter_end"]]
    return np.column_stack(cols).astype(float)


class RateModel:
    def fit(self, train):
        """train: cleaned rows with bad rates already removed."""
        df = add_features(train)
        y = np.log(df["posted_rate"] / df["distance"]).to_numpy()

        X = linear_inputs(df)
        self.coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        left_over = y - X @ self.coef

        self.trees = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=400, min_samples_leaf=40, random_state=42)
        self.trees.fit(df[TREE_FEATURES], left_over)
        left_over = left_over - self.trees.predict(df[TREE_FEATURES])

        lanes = pd.Series(left_over, index=df["lane"]).groupby(level=0).agg(["sum", "count"])
        self.lane_adjust = lanes["sum"] / (lanes["count"] + LANE_SHRINK)
        return self

    def predict(self, rows):
        df = add_features(rows)
        log_rpm = linear_inputs(df) @ self.coef + self.trees.predict(df[TREE_FEATURES])
        log_rpm += df["lane"].map(self.lane_adjust).fillna(0).to_numpy()  # new lane -> 0
        return np.exp(log_rpm) * df["distance"].to_numpy()
