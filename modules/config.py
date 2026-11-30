"""Общие настройки: пути не зависят от текущей рабочей папки."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = RAW_DIR / "rent_v20.csv"
DATA_DESCRIPTION_PATH = RAW_DIR / "data_description_v20.md"
TEST_PATH = INTERIM_DIR / "test.csv"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
REFERENCE_MODEL_PATH = MODELS_DIR / "reference_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessing.joblib"

TARGET = "rent_rub"
RANDOM_STATE = 42

# Проверено чтением исходного файла; CSV без BOM, разделитель — точка с запятой.
CSV_ENCODING = "utf-8"
CSV_SEPARATOR = ";"
CSV_DECIMAL = ","
DATE_FORMAT = "%d.%m.%Y %H:%M"
