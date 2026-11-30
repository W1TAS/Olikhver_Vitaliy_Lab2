"""Полиномиальная регрессия и общие метрики экспериментов."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from modules.preprocessing import SelectedPolynomialFeatures, build_preprocessor


def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def add_area_district_interactions(frame):
    interactions = (
        frame.filter(like="categorical__district_")
        .mul(frame["numeric__total_area"], axis=0)
        .add_prefix("area_x_")
    )
    return pd.concat([frame, interactions], axis=1)


def build_polynomial_model(*, imputation="median", interactions=False, features=None):
    preprocessing = build_preprocessor(polynomial=True, imputation=imputation)
    preprocessing.set_params(columns__categorical__encoder__drop="first")
    preprocessing.set_output(transform="pandas")
    steps = [("preprocessing", preprocessing)]
    if interactions:
        steps.append(("interactions", FunctionTransformer(add_area_district_interactions)))
    if features is not None:
        steps.append(("selection", ColumnTransformer(
            [("keep", "passthrough", features)], verbose_feature_names_out=False,
        )))
    steps.append(("model", LinearRegression()))
    return TransformedTargetRegressor(
        regressor=Pipeline(steps), func=np.log, inverse_func=np.exp,
    )


def add_selected_interactions(frame, features):
    interactions = {
        name: frame[name.removeprefix("area_x_")] * frame["numeric__total_area"]
        for name in features
    }
    return pd.concat([frame, pd.DataFrame(interactions, index=frame.index)], axis=1)


def build_compact_model(features, *, imputation="bayesian"):
    numeric_terms = [
        name.removeprefix("numeric__") for name in features if name.startswith("numeric__")
    ]
    interactions = [name for name in features if name.startswith("area_x_")]
    # Площадь нужна для взаимодействий, даже если отдельно она не выбрана.
    if interactions and "total_area" not in numeric_terms:
        numeric_terms.append("total_area")

    preprocessing = build_preprocessor(polynomial=True, imputation=imputation)
    preprocessing.set_params(
        columns__numeric__polynomial=SelectedPolynomialFeatures(numeric_terms),
        columns__categorical__encoder__drop="first",
    )
    preprocessing.set_output(transform="pandas")
    steps = [("preprocessing", preprocessing)]
    if interactions:
        steps.append(("interactions", FunctionTransformer(
            add_selected_interactions, kw_args={"features": interactions},
        )))
    steps.extend([
        ("selection", ColumnTransformer(
            [("keep", "passthrough", features)], verbose_feature_names_out=False,
        )),
        ("model", LinearRegression()),
    ])
    return TransformedTargetRegressor(
        regressor=Pipeline(steps), func=np.log, inverse_func=np.exp,
    )
