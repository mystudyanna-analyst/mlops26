import pickle
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__:
    from .s3_data import load_listings, validate_columns
else:
    from s3_data import load_listings, validate_columns


RANDOM_STATE = 42
MODEL_PATH = Path("model.pkl")
SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def build_preprocessor(features):
    numeric_columns = features.select_dtypes(include="number").columns
    categorical_columns = features.columns.difference(numeric_columns, sort=False)

    categorical_pipeline = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="__missing__"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def prepare_listings(listings):
    validate_columns(listings)
    # Сравниваем все столбцы, включая дату наблюдения и цену.
    clean = listings.drop_duplicates()
    if not (np.isfinite(clean["price"]) & (clean["price"] > 0)).all():
        raise ValueError("Для логарифма нужны конечные положительные значения price.")
    return clean


def log_price_model(estimator):
    return TransformedTargetRegressor(regressor=estimator, func=np.log, inverse_func=np.exp)


def compare_models(features, target, groups):
    fold_count = min(5, groups.nunique())
    if fold_count < 2:
        raise ValueError("Для сравнения нужно хотя бы два объявления в train.")

    folds = list(GroupKFold(n_splits=fold_count).split(features, target, groups))
    if any(len(validation) < 2 for _, validation in folds):
        raise ValueError("Для расчёта R² нужно хотя бы две строки в каждом фолде.")

    preprocessor = build_preprocessor(features)
    estimators = {
        "DummyRegressor (медиана)": DummyRegressor(strategy="median"),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    }

    print(f"Сравнение моделей на train, GroupKFold ({fold_count} фолдов)")
    results = []
    for name, estimator in estimators.items():
        pipeline = Pipeline([("preprocessing", preprocessor), ("model", log_price_model(estimator))])
        scores = cross_validate(
            pipeline, features, target, cv=folds, scoring=SCORING, error_score="raise"
        )
        mae = -scores["test_mae"].mean()
        rmse = -scores["test_rmse"].mean()
        r2 = scores["test_r2"].mean()
        print(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}, R²={r2:.3f}")
        results.append((mae, rmse, -r2, name, pipeline))

    _, _, _, best_name, best_pipeline = min(results, key=lambda result: result[:3])
    return best_name, best_pipeline


def split_data(listings):
    listings = prepare_listings(listings)
    groups = listings["listing_id"]
    target = listings["price"]
    features = listings.drop(columns=["listing_id", "price", "snapshot_date"])
    if groups.isna().any() or target.isna().any():
        raise ValueError("Столбцы listing_id и price должны быть заполнены.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_indices, test_indices = next(splitter.split(features, target, groups))
    if len(test_indices) < 2:
        raise ValueError("Для расчёта R² нужно хотя бы две строки в test.")

    train_features, test_features = features.iloc[train_indices], features.iloc[test_indices]
    train_target, test_target = target.iloc[train_indices], target.iloc[test_indices]
    train_groups = groups.iloc[train_indices]

    return train_features, test_features, train_target, test_target, train_groups


def main():
    listings = load_listings()
    train_features, test_features, train_target, test_target, train_groups = split_data(listings)
    name, model = compare_models(train_features, train_target, train_groups)
    model.fit(train_features, train_target)
    predictions = model.predict(test_features)

    print(f"Лучшая модель по MAE на train: {name}")
    print(
        f"Оценка на test: MAE={mean_absolute_error(test_target, predictions):.3f}, "
        f"RMSE={root_mean_squared_error(test_target, predictions):.3f}, "
        f"R²={r2_score(test_target, predictions):.3f}"
    )

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)
    print(f"Модель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
