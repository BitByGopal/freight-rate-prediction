"""Test the main model on the same three time-based folds as the baseline."""
from baseline import FOLDS, scores
from data import clean_features, flag_bad_rates, load, time_split
from model import RateModel

if __name__ == "__main__":
    df = clean_features(load("train_test.csv"))
    for start, end in FOLDS:
        train, test = time_split(df, start, end)
        train = train[~flag_bad_rates(train)]
        pred = RateModel().fit(train).predict(test)
        actual = test["posted_rate"].to_numpy()
        ok = ~flag_bad_rates(test)
        print(f"\nTest {start} to {end} (train {len(train):,}, test {len(test):,})")
        print("  all test loads     ", scores(actual, pred))
        print(f"  without {int((~ok).sum()):3d} bad rates", scores(actual[ok], pred[ok]))
