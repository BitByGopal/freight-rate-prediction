"""Train on all Jan-Oct data, then create both prediction files."""
import pandas as pd

from data import DATA, clean_features, flag_bad_rates, load
from model import GEO, RateModel

ROOT = DATA.parent

if __name__ == "__main__":
    train = clean_features(load("train_test.csv"))
    model = RateModel().fit(train[~flag_bad_rates(train)])

    # 1. The 12,000 validation loads, in the template's order
    val = clean_features(load("validation.csv"))
    val["predicted_rate"] = model.predict(val).round(2)
    out = pd.read_csv(DATA / "validation_predictions_template.csv")[["load_id"]]
    out = out.merge(val[["load_id", "predicted_rate"]], on="load_id", how="left", validate="1:1")
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    # 2. December chart: this file has no market_index or coordinates, so
    #    use each day's median market_index from validation.csv and the city coordinates.
    raw = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec = raw.assign(date=pd.to_datetime(raw["date"]))
    dec["market_index"] = dec["date"].map(val.groupby("date")["market_index"].median())
    for side in ("pickup", "delivery"):
        city = train.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first()
        dec = dec.join(city, on=side)
    assert dec[GEO + ["market_index"]].notna().all().all(), "missing December inputs"
    raw["predicted_rate"] = model.predict(dec).round(2)
    raw.to_csv(ROOT / "december_predictions.csv", index=False)

    print(f"Saved {len(out):,} validation predictions and {len(raw)} December predictions.")
