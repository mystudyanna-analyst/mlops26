"""Подготовить демонстрационные CSV из тестовой части ДЗ1."""
import argparse
import pickle
from pathlib import Path

import pandas as pd
from src.mlops26.train import split_data


def export(csv_path, model_path, output):
    listings = pd.read_csv(csv_path)
    _, X_test, _, _, _ = split_data(listings)
    test = listings.loc[X_test.index].copy()
    if test.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("Есть разные строки одного объявления на одну дату.")

    # Используем только собственный Pipeline из 02_pipeline.ipynb.
    with model_path.open("rb") as file:
        pipeline = pickle.load(file)
    if type(pipeline.named_steps["model"].regressor_).__name__ != "HistGradientBoostingRegressor":
        raise ValueError("Для примеров нужен Pipeline с градиентным бустингом из ДЗ1.")
    test["prediction"] = pipeline.predict(X_test)
    test["object_id"] = pd.factorize(test["listing_id"], sort=True)[0] + 1
    test = test.rename(columns={"price": "actual_price"})
    columns = ["object_id", "snapshot_date", "room_type", "prediction", "actual_price"]

    output.mkdir(exist_ok=True, parents=True)
    for date, part in test.groupby("snapshot_date"):
        name = pd.Timestamp(date).strftime("%Y-%m-%d") + ".csv"
        part[columns].sort_values("object_id").to_csv(output / name, index=False)
        print(name, len(part))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/listings.csv"))
    parser.add_argument("--model", type=Path, default=Path("model.pkl"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    export(args.csv, args.model, args.output)

