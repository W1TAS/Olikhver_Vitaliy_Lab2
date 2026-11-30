"""Обработка признаков аренды и конвейер предобработки."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from modules.config import RANDOM_STATE
from modules.data_io import convert_rent_types

NUMERIC_FEATURES = [
    "building_age", "floors_total", "floor", "relative_floor", "total_area",
    "living_area", "kitchen_area", "ceiling_height", "balcony",
    "metro_distance_m", "distance_to_center_km", "max_tenants", "rooms_count",
]
BASE_NUMERIC_FEATURES = [name for name in NUMERIC_FEATURES if name != "relative_floor"]
CATEGORICAL_FEATURES = [
    "district", "house_type", "elevator", "renovation",
    "furniture", "appliances", "parking", "pets_allowed", "seller_type",
]
BINARY_FEATURES = ["large_total_area"]
GROUPED_AREA_FEATURES = ["total_area", "living_area"]
HOUSE_TYPE_ALIASES = {
    "панель": "панельный", "панельн.": "панельный", "панельный дом": "панельный",
    "кирпич": "кирпичный", "кирпичный дом": "кирпичный",
    "монолит": "монолитный", "монолитный дом": "монолитный",
    "блочн.": "блочный", "блочный дом": "блочный",
    "дерево": "деревянный", "деревян.": "деревянный", "деревянный дом": "деревянный",
}


class SelectedPolynomialFeatures(TransformerMixin, BaseEstimator):
    """Вычислить только выбранные степени и произведения в заданном порядке."""

    def __init__(self, terms):
        self.terms = terms

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        template = PolynomialFeatures(degree=2, include_bias=False).fit(X)
        positions = pd.Index(template.get_feature_names_out()).get_indexer(self.terms)
        if (positions < 0).any():
            raise ValueError("В списке есть неизвестный полиномиальный член.")
        self.factors_ = [
            np.repeat(np.arange(self.n_features_in_), powers)
            for powers in template.powers_[positions]
        ]
        self.n_output_features_ = len(self.terms)
        return self

    def transform(self, X):
        check_is_fitted(self, "factors_")
        values = np.asarray(X, dtype=float)
        return np.column_stack([
            np.prod(values[:, factors], axis=1) for factors in self.factors_
        ])

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "factors_")
        return np.asarray(self.terms, dtype=object)


def prepare_rent_features(
    frame: pd.DataFrame, large_area_threshold: float = 300.0, area_tolerance: float = 0.2,
) -> pd.DataFrame:
    """Исправить известные аномалии и создать признаки, сохранив строки и индекс."""
    data = frame.copy()
    for column in CATEGORICAL_FEATURES + ["rooms"]:
        data[column] = data[column].str.strip().str.lower()
    data["house_type"] = data["house_type"].replace(HOUSE_TYPE_ALIASES)
    data["rooms_count"] = pd.to_numeric(data["rooms"].replace("студия", "0"))

    centimetres = data["ceiling_height"].between(200, 500)
    data.loc[centimetres, "ceiling_height"] /= 100
    data["metro_distance_m"] = data["metro_distance_m"].replace(99999, np.nan)

    floor_conflict = data["floor"] > data["floors_total"]
    data.loc[floor_conflict, ["floor", "floors_total"]] = np.nan

    large_area = data["total_area"] > large_area_threshold
    data["large_total_area"] = large_area.astype(int)
    data.loc[large_area, "total_area"] = np.nan

    # Допуск учитывает округление каждой площади до десятых долей м².
    area_conflict = (
        (data["living_area"] > data["total_area"] + area_tolerance)
        | (data["kitchen_area"] > data["total_area"] + area_tolerance)
        | (data["living_area"] + data["kitchen_area"] > data["total_area"] + area_tolerance)
    )
    # При противоречии неизвестно, какое из трёх измерений ошибочно.
    data.loc[area_conflict, ["total_area", "living_area", "kitchen_area"]] = np.nan

    data["building_age"] = data["publication_date"].dt.year - data["year_built"]
    data["relative_floor"] = data["floor"] / data["floors_total"]
    # Исходная категория комнат нужна для заполнения площадей по группам.
    features = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES + ["rooms"]].copy()
    features[NUMERIC_FEATURES] = features[NUMERIC_FEATURES].astype(float)
    # NumPy-пропуски одинаково обрабатываются всеми ветками ColumnTransformer.
    features[CATEGORICAL_FEATURES] = (
        features[CATEGORICAL_FEATURES].astype(object)
        .where(features[CATEGORICAL_FEATURES].notna(), np.nan)
    )
    return features


def constrain_imputed_areas(original: pd.DataFrame, filled: pd.DataFrame) -> pd.DataFrame:
    """Ограничить заполненные площади, сохранив известные значения."""
    result = filled.copy()
    known_parts = original[["living_area", "kitchen_area"]].sum(axis=1, min_count=1)
    result["total_area"] = result["total_area"].where(
        original["total_area"].notna(), result["total_area"].clip(lower=known_parts),
    )
    living_limit = (result["total_area"] - original["kitchen_area"].fillna(0)).clip(lower=0)
    result["living_area"] = result["living_area"].where(
        original["living_area"].notna(), result["living_area"].clip(lower=0, upper=living_limit),
    )
    kitchen_limit = (result["total_area"] - result["living_area"]).clip(lower=0)
    result["kitchen_area"] = result["kitchen_area"].where(
        original["kitchen_area"].notna(), result["kitchen_area"].clip(lower=0, upper=kitchen_limit),
    )
    return result


class RoomAreaImputer(TransformerMixin, BaseEstimator):
    """Заполнить площади по комнатам с учётом известных размеров квартиры."""

    def __init__(self, strategy="median"):
        self.strategy = strategy

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.group_values_ = X.groupby("rooms")[GROUPED_AREA_FEATURES].agg(self.strategy)
        self.fallback_values_ = X[GROUPED_AREA_FEATURES].agg(self.strategy)
        self.kitchen_value_ = X["kitchen_area"].agg(self.strategy)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "group_values_")
        result = X[BASE_NUMERIC_FEATURES].copy()
        for column in GROUPED_AREA_FEATURES:
            group_values = X["rooms"].map(self.group_values_[column])
            result[column] = result[column].fillna(group_values).fillna(self.fallback_values_[column])
        result["kitchen_area"] = result["kitchen_area"].fillna(self.kitchen_value_)

        return constrain_imputed_areas(X, result)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(BASE_NUMERIC_FEATURES, dtype=object)


class RentNumericImputer(TransformerMixin, BaseEstimator):
    """Заполнить исходные числа и вычислить относительный этаж после заполнения."""

    def __init__(self, strategy="median", random_state=RANDOM_STATE):
        self.strategy = strategy
        self.random_state = random_state

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        if self.strategy in ("median", "mean"):
            self.area_imputer_ = RoomAreaImputer(strategy=self.strategy).fit(X)
            self.imputer_ = SimpleImputer(strategy=self.strategy).fit(self.area_imputer_.transform(X))
        elif self.strategy == "knn":
            from sklearn.impute import KNNImputer

            self.imputer_ = Pipeline([
                ("scaler", StandardScaler()), ("knn", KNNImputer(n_neighbors=5)),
            ]).fit(X[BASE_NUMERIC_FEATURES])
        elif self.strategy == "bayesian":
            from sklearn.experimental import enable_iterative_imputer  # noqa: F401
            from sklearn.impute import IterativeImputer
            from sklearn.linear_model import BayesianRidge

            self.imputer_ = IterativeImputer(
                estimator=Pipeline([("scaler", StandardScaler()), ("model", BayesianRidge())]),
                initial_strategy="median", min_value=0, max_iter=30, random_state=self.random_state,
            ).fit(X[BASE_NUMERIC_FEATURES])
        else:
            raise ValueError(f"Неизвестный способ заполнения: {self.strategy}")
        return self

    def transform(self, X):
        check_is_fitted(self, "imputer_")
        numeric = (
            self.area_imputer_.transform(X) if self.strategy in ("median", "mean")
            else X[BASE_NUMERIC_FEATURES]
        )
        values = self.imputer_.transform(numeric)
        if self.strategy == "knn":
            values = self.imputer_["scaler"].inverse_transform(values)
        filled = pd.DataFrame(values, columns=BASE_NUMERIC_FEATURES, index=X.index)
        filled = filled.where(X[BASE_NUMERIC_FEATURES].isna(), X[BASE_NUMERIC_FEATURES])
        filled = constrain_imputed_areas(X, filled)
        filled["relative_floor"] = filled["floor"] / filled["floors_total"]
        return filled[NUMERIC_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(NUMERIC_FEATURES, dtype=object)


def build_preprocessor(*, polynomial: bool = False, imputation: str = "median") -> Pipeline:
    """Создать новый конвейер; медианы, категории и масштаб определяются при fit."""
    numeric_steps = [
        ("imputer", RentNumericImputer(strategy=imputation)),
    ]
    if polynomial:
        numeric_steps.extend([
            ("center", StandardScaler(with_std=False)),
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
        ])
    numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="неизвестно")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES + ["rooms"]),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("missing", MissingIndicator(error_on_new=False), NUMERIC_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
    ])
    return Pipeline([
        ("types", FunctionTransformer(convert_rent_types)),
        ("features", FunctionTransformer(
            prepare_rent_features,
            kw_args={"large_area_threshold": 300.0, "area_tolerance": 0.2},
        )),
        ("columns", columns),
    ])
