from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest

from src.mlops26 import s3_data
from src.mlops26.train import split_data


@pytest.fixture
def s3(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in s3_data.REQUIRED_SETTINGS:
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")
    client = Mock()
    monkeypatch.setattr(s3_data.boto3, "client", Mock(return_value=client))
    return client


def test_read_csv(s3, listings):
    body = BytesIO(listings.to_csv(index=False).encode())
    s3.get_object.return_value = {"Body": body}
    result = s3_data.load_listings()
    s3.get_object.assert_called_once_with(Bucket="test", Key="prepared/listings.csv")
    pd.testing.assert_frame_equal(result, listings, check_like=True)


@pytest.mark.parametrize("column", sorted(s3_data.REQUIRED_COLUMNS))
def test_missing_column(s3, listings, column):
    csv = listings.drop(columns=column).to_csv(index=False)
    s3.get_object.return_value = {"Body": BytesIO(csv.encode())}
    with pytest.raises(ValueError, match=column):
        s3_data.load_listings()


def test_extra_column(s3, listings):
    raw = listings.assign(price_copy=listings["price"])
    body = BytesIO(raw.to_csv(index=False).encode())
    s3.get_object.return_value = {"Body": body}
    with pytest.raises(ValueError, match="price_copy"):
        s3_data.load_listings(nrows=0)
    with pytest.raises(ValueError, match="price_copy"):
        split_data(raw)


def test_missing_snapshot_date(listings):
    with pytest.raises(ValueError, match="snapshot_date"):
        split_data(listings.drop(columns="snapshot_date"))


def test_repeated_column(listings):
    raw = pd.concat([listings, listings[["beds"]]], axis=1)
    with pytest.raises(ValueError, match="повторяются"):
        split_data(raw)


def test_feature_columns(listings, features):
    X_train, X_test, y_train, y_test, _ = split_data(listings)
    for X, y in [(X_train, y_train), (X_test, y_test)]:
        pd.testing.assert_frame_equal(X, features.loc[X.index])
        pd.testing.assert_series_equal(y, listings.loc[X.index, "price"])


def test_groups_do_not_overlap(listings):
    X_train, X_test, _, _, train_groups = split_data(listings)
    test_groups = listings.loc[X_test.index, "listing_id"]
    pd.testing.assert_series_equal(train_groups, listings.loc[X_train.index, "listing_id"])
    assert set(train_groups).isdisjoint(test_groups)
    assert sorted([*X_train.index, *X_test.index]) == list(listings.index)


def test_only_exact_duplicates_are_removed(listings):
    from src.mlops26.train import prepare_listings

    changed = listings.iloc[[0]].assign(price=1234)
    expected = pd.concat([listings, changed], ignore_index=True)
    raw = pd.concat([expected, listings.iloc[[0]]], ignore_index=True)
    pd.testing.assert_frame_equal(prepare_listings(raw), expected)
    train, test, *_ = split_data(raw)
    assert len(train) + len(test) == len(expected)


@pytest.mark.parametrize("price", [0, -1, float("inf"), float("nan")])
def test_invalid_price(listings, price):
    with pytest.raises(ValueError, match="price"):
        split_data(listings.assign(price=price))
