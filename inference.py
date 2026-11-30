"""Прогнозы сохранённого Pipeline и метрики на всём сыром тесте."""

import argparse
from pathlib import Path

from modules.config import MODEL_PATH, TARGET


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Прогноз аренды и оценка качества на сырой тестовой выборке."
    )
    parser.add_argument(
        "--test_path", type=Path, required=True, help="Путь к сырой тестовой CSV-выборке."
    )
    parser.add_argument(
        "--model_path", type=Path, default=MODEL_PATH,
        help="Путь к Pipeline предобработки и модели в формате joblib."
    )
    return parser


def run_inference(test_path: Path, model_path: Path) -> tuple[Path, Path]:
    """Применить обученный Pipeline, не изменяя состав тестовой выборки."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Модель не найдена: {model_path}. Сначала сохраните обученный Pipeline."
        )

    import joblib
    import numpy as np
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

    from modules.data_io import convert_rent_prices, read_rent_csv, write_rent_csv

    raw_test = read_rent_csv(test_path)
    if TARGET not in raw_test.columns:
        raise ValueError(f"Для оценки качества в тесте нужен столбец {TARGET}.")
    if len(raw_test) < 2:
        raise ValueError("Для расчёта R² нужны хотя бы две строки теста.")

    y_test = convert_rent_prices(raw_test[TARGET]).to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(y_test).all():
        raise ValueError(
            "В тесте есть пропущенные или бесконечные цены. "
            "Метрики требуются на всём тесте, поэтому строки не удаляются."
        )

    pipeline = joblib.load(model_path)
    predictions = np.asarray(pipeline.predict(raw_test.drop(columns=TARGET)), dtype=float)
    if predictions.shape != (len(raw_test),) or not np.isfinite(predictions).all():
        raise ValueError("Pipeline должен вернуть по одному конечному прогнозу на строку.")

    metrics_line = (
        f"R2={r2_score(y_test, predictions):.10g}"
        f"|MAE={mean_absolute_error(y_test, predictions):.10g}"
        f"|RMSE={root_mean_squared_error(y_test, predictions):.10g}"
    )
    predictions_path = test_path.with_name(f"{test_path.stem}_predicts.csv")
    metrics_path = test_path.with_name(f"{test_path.stem}_metrics.txt")

    # В выходном CSV сохраняем исходные столбцы, а не преобразованную таблицу.
    result = raw_test.copy()
    result["predict"] = predictions
    write_rent_csv(result, predictions_path)
    metrics_path.write_text(metrics_line + "\n", encoding="utf-8")
    print(metrics_line)
    return predictions_path, metrics_path


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        predictions_path, metrics_path = run_inference(args.test_path, args.model_path)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(status=1, message=f"{error}\n")
    print(f"Предсказания: {predictions_path}")
    print(f"Метрики: {metrics_path}")


if __name__ == "__main__":
    main()
