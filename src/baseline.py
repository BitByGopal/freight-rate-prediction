"""Baseline: distance + equipment only. Every later model must beat this."""
import numpy as np

from data import clean_features, flag_bad_rates, load, simple_design, time_split

FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]


def scores(actual, predicted):
    err = np.abs(actual - predicted)
    return f"MAE ${err.mean():7.2f} | MAPE {100 * (err / actual).mean():5.2f}% | RMSE ${np.sqrt((err**2).mean()):7.2f}"


if __name__ == "__main__":
    df = clean_features(load("train_test.csv"))
    for start, end in FOLDS:
        train, test = time_split(df, start, end)
        train = train[~flag_bad_rates(train)]  # drop bad rates from training only
        coef, *_ = np.linalg.lstsq(simple_design(train), np.log(train["posted_rate"]), rcond=None)
        pred = np.exp(simple_design(test) @ coef)
        actual = test["posted_rate"].to_numpy()
        ok = ~flag_bad_rates(test)
        print(f"\nTest {start} to {end} (train {len(train):,}, test {len(test):,})")
        print("  all test loads     ", scores(actual, pred))
        print(f"  without {int((~ok).sum()):3d} bad rates", scores(actual[ok], pred[ok]))
