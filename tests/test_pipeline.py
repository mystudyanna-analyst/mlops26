import pickle

import numpy as np

from src.mlops26.train import build_preprocessor


def test_numeric_imputation(features):
    preprocessor = build_preprocessor(features).fit(features)
    rows = features.iloc[:2].copy()
    rows["bathrooms"] = [100, np.nan]
    values = preprocessor.transform(rows)
    column = list(preprocessor.get_feature_names_out()).index("numeric__bathrooms")
    assert values[1, column] == features["bathrooms"].median()
    assert np.isfinite(values).all()


def test_categorical_imputation(features):
    preprocessor = build_preprocessor(features).fit(features)
    values = preprocessor.transform(features)
    names = list(preprocessor.get_feature_names_out())
    column = names.index("categorical__room_type___missing__")
    np.testing.assert_array_equal(values[:, column], features["room_type"].isna())


def test_unknown_category(fitted_pipeline, features):
    row = features.iloc[[0]].assign(room_type="New category")
    assert np.isfinite(fitted_pipeline.predict(row)).all()


def test_one_prediction_per_row(fitted_pipeline, features):
    prediction = fitted_pipeline.predict(features)
    assert prediction.shape == (len(features),)
    assert np.all(prediction > 0)
    assert np.ptp(prediction) > 0
    assert np.isfinite(prediction).all()


def test_pickle_preserves_predictions(model_path, fitted_pipeline, features):
    with model_path.open("rb") as file:
        restored = pickle.load(file)
    np.testing.assert_array_equal(restored.predict(features), fitted_pipeline.predict(features))


def test_log_price_roundtrip():
    from sklearn.dummy import DummyRegressor
    from src.mlops26.train import log_price_model

    X = np.array([[1], [2]])
    model = log_price_model(DummyRegressor()).fit(X, [10, 40])
    np.testing.assert_allclose(model.regressor_.predict(X), np.log(20))
    np.testing.assert_allclose(model.predict(X), 20)
