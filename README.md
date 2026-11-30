# Лабораторная работа 2. Модель цены аренды квартиры

Итоговая модель — полиномиальная линейная регрессия для логарифма цены с 66 отобранными признаками.
На 2 630 объявлениях теста MAE составила 3 545,29 ₽, RMSE — 5 209,37 ₽, R² — 0,9159.

## Окружение

Python **3.14.7**. Команды выполняются из корня проекта:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name sber-lab2 --display-name "Python (SBER Lab2)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m jupyterlab
```

Выберите ядро `Python (SBER Lab2)`. Jupyter можно запускать из корня проекта
или папки `notebooks/`. Число потоков фиксируется для воспроизводимости,
в том числе выбора соседей kNN при одинаковых расстояниях.

## Данные и порядок запуска

Поместите `rent_v20.csv` и `data_description_v20.md` в `data/raw/`.

Выполните ноутбуки по порядку:

1. `notebooks/01_preparation.ipynb` — чтение, временное разбиение, аудит train,
   подготовка данных и сохранение предобработки.
2. `notebooks/02_modeling.ipynb` — сравнение DummyRegressor, линейных моделей,
   дерева, kNN и SVR на validation; сохранение исходной полиномиальной модели.
3. `notebooks/03_improvements.ipynb` — сравнение предобработки, отбор признаков,
   интерпретация и анализ ошибок; обучение итогового Pipeline на train + validation.

Затем запустите инференс:

```bash
python inference.py --test_path data/interim/test.csv
```

По умолчанию загружается `models/best_model.joblib`; другой путь можно передать
через `--model_path`.

## Файлы

- `requirements.txt` — точные версии зависимостей.
- `inference.py` — загрузка модели, прогнозы и метрики на сыром тесте.
- `modules/config.py` — пути, формат CSV и `RANDOM_STATE = 42`.
- `modules/data_io.py` — чтение, запись и приведение типов.
- `modules/preprocessing.py` — очистка, заполнение и построение признаков.
- `modules/modeling.py` — Pipeline моделей, взаимодействия и общие метрики.
- `notebooks/` — три основных ноутбука в порядке, указанном выше.
- `data/raw/` — исходные файлы; `data/interim/test.csv` — сырой тест.
- `data/processed/train_input.csv`, `validation_input.csv` — строковые входы Pipeline с ценой.
- `data/processed/train.csv`, `validation.csv` — подготовленные числовые таблицы из 01.
- `models/preprocessing.joblib` — предобработка из 01.
- `models/reference_model.joblib` — исходная полиномиальная модель из 02 для сравнений в 03.
- `models/best_model.joblib` — итоговая модель вместе с предобработкой.
- `models/model_metadata.json` — настройки, выбранные признаки, критерий отбора и метрики.

## Использование ИИ

ИИ-ассистент использовался для обсуждения методов, разбора ошибок, доработки отдельных фрагментов кода, построения графиков и написания README.md.
Все материалы, подготовленные с помощью ИИ, были проверены самостоятельно.
