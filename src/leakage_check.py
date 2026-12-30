"""Shows why quote_signal is dropped and why a random split is misleading."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from data import clean_features, flag_bad_rates, load

BASE = ["distance", "weight", "market_index", "pickup_lat", "pickup_lon",
        "delivery_lat", "delivery_lon", "is_reefer", "is_flatbed", "month"]

if __name__ == "__main__":
    df = clean_features(load("train_test.csv"))
    df["bad"] = flag_bad_rates(df)
    df["month"] = df["date"].dt.month
    df["is_reefer"] = (df["equipment"] == "Reefer").astype(int)
    df["is_flatbed"] = (df["equipment"] == "Flatbed").astype(int)
    df["rpm"] = df["posted_rate"] / df["distance"]
    good = df[~df["bad"]]

    print("Rank correlation of quote_signal with rate per mile, by month:")
    for month, g in good.groupby("month"):
        print(f"  {month:2d}: {g['quote_signal'].rank().corr(g['rpm'].rank()):+.3f}")

    def mape(tr, te, cols):
        model = HistGradientBoostingRegressor(random_state=42).fit(tr[cols], np.log(tr["rpm"]))
        pred = np.exp(model.predict(te[cols])) * te["distance"]
        return 100 * (abs(pred - te["posted_rate"]) / te["posted_rate"]).mean()

    print("\nMAPE of the same model:      without   with quote_signal")
    splits = [("random split", *train_test_split(good, test_size=0.2, random_state=42))]
    for m in range(5, 11):  # train on all earlier months, test on the next one
        splits.append((f"test month {m}", good[good["month"] < m], good[good["month"] == m]))
    for name, tr, te in splits:
        print(f"  {name:22s} {mape(tr, te, BASE):8.2f}% {mape(tr, te, BASE + ['quote_signal']):8.2f}%")

    # No answers exist for Nov-Dec, so compare quote_signal with our own predicted rate per mile.
    val = clean_features(load("validation.csv"))
    val["is_reefer"] = (val["equipment"] == "Reefer").astype(int)
    val["is_flatbed"] = (val["equipment"] == "Flatbed").astype(int)
    cols = [c for c in BASE if c != "month"]
    model = HistGradientBoostingRegressor(random_state=42).fit(good[cols], np.log(good["rpm"]))
    val["pred"] = model.predict(val[cols])
    print("\nvalidation.csv: rank correlation of quote_signal with predicted rate per mile:")
    for month, g in val.groupby(val["date"].dt.month):
        print(f"  {month}: {g['quote_signal'].rank().corr(g['pred'].rank()):+.3f}")
