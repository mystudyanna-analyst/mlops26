import pickle

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline

from api import main as api
from src.mlops26.train import RANDOM_STATE, build_preprocessor, log_price_model


@pytest.fixture
def listings():
    # Два снимка каждого из пяти объявлений.
    data = pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5],
        "latitude": [40.71, 40.72, 40.73, 40.74, 40.75],
        "longitude": [-73.95, -73.96, -73.97, -73.98, -73.99],
        "accommodates": [1, 2, 3, 4, 6],
        "bathrooms": [1, np.nan, 1, 2, 3],
        "bedrooms": [1, 1, 2, 2, 3],
        "beds": [1, 1, 2, 3, 4],
        "minimum_nights": [1, 2, 1, 3, 2],
        "neighbourhood_cleansed": ["Queens", "Queens", "Brooklyn", "Manhattan", "Brooklyn"],
        "property_type": ["Room", "Room", "Apartment", "Apartment", "House"],
        "room_type": ["Private room", np.nan, "Entire home/apt", "Entire home/apt", "Entire home/apt"],
        "price": [60, 85, 140, 210, 300],
    })
    march = data.assign(snapshot_date="2026-03-21")
    june = data.assign(snapshot_date="2026-06-19", price=data["price"] + 10)
    return pd.concat([march, june], ignore_index=True)


@pytest.fixture
def features(listings):
    return listings.drop(columns=["listing_id", "snapshot_date", "price"])


@pytest.fixture(params=["rf", "hgb"])
def fitted_pipeline(request, features, listings):
    if request.param == "hgb":
        # Для десяти строк в фикстуре уменьшаем минимальный размер листа.
        model = HistGradientBoostingRegressor(
            max_iter=10, min_samples_leaf=2, early_stopping=False, random_state=RANDOM_STATE
        )
    else:
        model = RandomForestRegressor(n_estimators=5, random_state=RANDOM_STATE)
    pipeline = Pipeline([("preprocessing", build_preprocessor(features)), ("model", log_price_model(model))])
    return pipeline.fit(features, listings["price"])


@pytest.fixture
def model_path(fitted_pipeline, tmp_path):
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    return path


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    with TestClient(api.app) as test_client:
        yield test_client
