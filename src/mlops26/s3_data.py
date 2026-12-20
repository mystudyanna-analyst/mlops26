from os import environ

import boto3
import pandas as pd
from dotenv import dotenv_values

REQUIRED_SETTINGS = (
    "S3_BUCKET",
    "S3_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)
FEATURE_COLUMNS = {
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
    "minimum_nights", "neighbourhood_cleansed", "property_type", "room_type",
}
REQUIRED_COLUMNS = FEATURE_COLUMNS | {"listing_id", "snapshot_date", "price"}


def validate_columns(listings):
    columns = set(listings.columns)
    missing = REQUIRED_COLUMNS - columns
    extra = columns - REQUIRED_COLUMNS
    errors = []
    if missing:
        errors.append("Нет столбцов: " + ", ".join(sorted(missing)))
    if extra:
        errors.append("Лишние столбцы: " + ", ".join(sorted(extra)))
    if listings.columns.has_duplicates:
        errors.append("Имена столбцов повторяются")
    if errors:
        raise ValueError(". ".join(errors))


def load_listings(nrows=None):
    settings = dotenv_values(".env")
    settings.update(environ)
    missing_settings = [name for name in REQUIRED_SETTINGS if not settings.get(name)]
    if missing_settings:
        raise ValueError(f"Не заданы параметры S3: {', '.join(missing_settings)}")

    s3 = boto3.client(
        "s3",
        endpoint_url=settings.get("S3_ENDPOINT_URL") or "https://storage.yandexcloud.net",
        region_name=settings.get("AWS_DEFAULT_REGION") or "ru-central1",
        aws_access_key_id=settings["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=settings["AWS_SECRET_ACCESS_KEY"],
    )

    response = s3.get_object(Bucket=settings["S3_BUCKET"], Key=settings["S3_KEY"])
    with response["Body"] as body:
        listings = pd.read_csv(body, nrows=nrows)

    validate_columns(listings)
    return listings


if __name__ == "__main__":
    header = load_listings(nrows=0)
    print("Схема CSV проверена")
    print("Столбцы CSV:", ", ".join(header.columns))
