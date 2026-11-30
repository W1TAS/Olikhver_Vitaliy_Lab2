"""Общие правила чтения CSV и приведения типов для обучения и инференса."""

from pathlib import Path

import pandas as pd

from modules.config import (
    CSV_DECIMAL, CSV_ENCODING, CSV_SEPARATOR, DATE_FORMAT, TARGET,
)

INTEGER_COLUMNS = [
    "year_built", "floors_total", "floor", "balcony", "metro_distance_m",
    "description_length", "photos_count", "max_tenants",
]
FLOAT_COLUMNS = [
    "total_area", "living_area", "kitchen_area", "ceiling_height",
    "distance_to_center_km",
]


def read_rent_csv(path: str | Path) -> pd.DataFrame:
    """Прочитать все поля строками, сохранив их исходную запись и пустые поля."""
    return pd.read_csv(
        path, encoding=CSV_ENCODING, sep=CSV_SEPARATOR,
        dtype=str, keep_default_na=False,
    )


def convert_rent_prices(values: pd.Series) -> pd.Series:
    """Разобрать цену с пробелами и десятичной запятой."""
    if not pd.api.types.is_numeric_dtype(values):
        values = (
            values.str.replace(r"\s+", "", regex=True)
            .str.replace(CSV_DECIMAL, ".", regex=False)
            .replace("", pd.NA)
        )
    return pd.to_numeric(values, errors="raise").astype("Float64")


def convert_rent_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Привести типы после read_rent_csv, сохранив строки и пропуски."""
    data = frame.replace("", pd.NA).copy()
    for column in INTEGER_COLUMNS + FLOAT_COLUMNS:
        values = data[column]
        if not pd.api.types.is_numeric_dtype(values):
            values = values.str.replace(CSV_DECIMAL, ".", regex=False)
        data[column] = pd.to_numeric(values, errors="raise")
    data[INTEGER_COLUMNS] = data[INTEGER_COLUMNS].astype("Int64")
    data[FLOAT_COLUMNS] = data[FLOAT_COLUMNS].astype("float64")

    if TARGET in data.columns:
        data[TARGET] = convert_rent_prices(data[TARGET])

    data["listing_id"] = data["listing_id"].astype("string")
    data["rooms"] = data["rooms"].astype("string")
    data["publication_date"] = pd.to_datetime(
        data["publication_date"], format=DATE_FORMAT, errors="raise"
    )
    return data


def write_rent_csv(frame: pd.DataFrame, path: str | Path) -> None:
    """Сохранить CSV с форматом чисел и дат исходной выгрузки, без индекса."""
    frame.to_csv(
        path, encoding=CSV_ENCODING, sep=CSV_SEPARATOR, decimal=CSV_DECIMAL,
        date_format=DATE_FORMAT, index=False,
    )
