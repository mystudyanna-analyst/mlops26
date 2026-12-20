import math

import pytest

from api.main import ListingFeatures
from src.mlops26.s3_data import FEATURE_COLUMNS


def test_api_fields_match_training_features():
    assert set(ListingFeatures.model_fields) == FEATURE_COLUMNS


def test_predict(client, features):
    row = features.iloc[0].to_dict()
    row["bathrooms"] = None
    response = client.post("/predict", json=row)
    assert response.status_code == 200
    assert math.isfinite(response.json()["prediction"])


def test_api_matches_pipeline(client, features, fitted_pipeline):
    row = features.iloc[[3]]
    expected = fitted_pipeline.predict(row)[0]
    response = client.post("/predict", json=row.iloc[0].to_dict())
    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(expected)


def test_missing_feature(client, features):
    row = features.iloc[0].to_dict()
    del row["latitude"]
    response = client.post("/predict", json=row)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "latitude"]
