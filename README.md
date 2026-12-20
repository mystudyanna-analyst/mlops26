# Обучение и запуск модели прогноза стоимости аренды в Лондоне

Задача проекта — автоматизировать обучение модели на данных Inside Airbnb и получение прогнозов через API. После настройки доступа к S3 весь процесс запускается одной командой Docker Compose. Выполнять ноутбуки и вручную переносить модель в контейнер не требуется.

После сравнения четырёх моделей обработка признаков и выбранная модель были сохранены в одном sklearn Pipeline. Обучение и FastAPI вынесены в отдельные контейнеры. Для учёта экспериментов подключён MLflow, для проверки изменений — GitHub Actions, для анализа прогнозов — Streamlit.

## Структура репозитория

- [01_training.ipynb](01_training.ipynb) — подготовка данных и сравнение моделей.
- [02_pipeline.ipynb](02_pipeline.ipynb) — сохранение Pipeline и проверка прогнозов после загрузки.
- [03_mlflow.ipynb](03_mlflow.ipynb) — параметры и результаты восьми запусков.
- [src/mlops26](src/mlops26/) — чтение CSV из S3, проверка столбцов и обучение.
- [api/main.py](api/main.py) — обработка запросов `POST /predict`.
- [Dockerfile.train](Dockerfile.train), [Dockerfile.api](Dockerfile.api) и [compose.yaml](compose.yaml) — сборка и запуск контейнеров.
- [tests](tests/) и [tests.yml](.github/workflows/tests.yml) — тесты и их запуск в GitHub Actions.
- [streamlit_app](streamlit_app/) — приложение, скрипт выгрузки и примеры прогнозов.

## Результаты

После удаления 960 полных дубликатов осталось 19 191 наблюдение по 8 986 объявлениям. Данные разделены по `listing_id`, чтобы одно объявление за разные даты не попало одновременно в обучение и тест. Из-за большого разброса цен при обучении использовался натуральный логарифм цены (`price`). Перед расчётом метрик и выдачей ответа API прогноз переводится в исходную шкалу.

Для сравнения моделей использованы средние значения метрик на пяти фолдах GroupKFold с группировкой по объявлениям.

| Модель | MAE | RMSE | R² |
|---|---:|---:|---:|
| DummyRegressor (медиана) | 147,123 | 426,975 | −0,039 |
| Ridge | 96,160 | 385,505 | 0,196 |
| RandomForestRegressor | 90,771 | 373,837 | 0,254 |
| HistGradientBoostingRegressor | 88,495 | 371,935 | 0,268 |

По минимальной MAE выбран HistGradientBoostingRegressor. На тестовой выборке MAE составила 90,771, RMSE — 345,475, R² — 0,242.

После сохранения и загрузки Pipeline прогнозы совпали для всех 3 892 строк теста. При повторном обучении в Docker на Python 3.12 была выбрана та же модель, что и в ноутбуке на Python 3.14. Значения всех трёх метрик совпали до третьего знака после запятой.

Из восьми вариантов, зарегистрированных в MLflow, наименьшую MAE на кросс-валидации показал бустинг с L2-регуляризацией. На тесте MAE снизилась всего на 0,08%, а RMSE выросла. Для API сохранена базовая конфигурация бустинга.

## Установка и запуск

Команды приведены для PowerShell и Python 3.14. После клонирования все команды выполняются из корня проекта. После `cd mlops26` можно сразу перейти к [запуску Streamlit](#streamlit) с готовыми примерами.

```powershell
git clone https://github.com/mystudyanna-analyst/mlops26.git
cd mlops26
```

Для Docker достаточно создать и заполнить файл `.env`. Если он уже настроен, пропустите копирование шаблона.

```powershell
Copy-Item .env.example .env
```

Файл `s3://mlops26-course-bucket/prepared/listings.csv` хранится в Yandex Object Storage. В [шаблоне](.env.example) уже указаны `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_KEY` и `AWS_DEFAULT_REGION`. В локальном `.env` укажите `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` с доступом на чтение.

Для локального запуска ноутбуков установите зависимости, проверьте доступ к S3 и откройте JupyterLab.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab
.\.venv\Scripts\python.exe .\src\mlops26\s3_data.py
.\.venv\Scripts\python.exe -m jupyterlab
```

Ноутбуки выполняются независимо друг от друга, ячейки — сверху вниз. При наличии `data/listings.csv` используется локальная копия, иначе данные загружаются из S3 через `boto3`.

## Docker и API

```powershell
docker compose up --build
```

Сервис `train` загружает данные из S3, сравнивает модели и сохраняет выбранный Pipeline в `/artifacts/model.pkl`. После завершения обучения с кодом 0 запускается `api`. Он читает модель из общего тома `model_artifacts` без повторного обучения.

Для запуска только обучения используется `docker compose up --build --exit-code-from train train`.

Пример запроса для квартиры в Вестминстере. После запуска API команду можно выполнить во втором окне PowerShell.

```powershell
$body = @{
    latitude = 51.51
    longitude = -0.13
    accommodates = 2
    bathrooms = 1
    bedrooms = 1
    beds = 1
    minimum_nights = 2
    neighbourhood_cleansed = "Westminster"
    property_type = "Entire rental unit"
    room_type = "Entire home/apt"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post `
    -ContentType "application/json" -Body $body
```

[Ответ API](https://github.com/user-attachments/assets/9aeea27b-223c-43c4-ae0e-e9e80410bf7a) — `{"prediction": 291.6241176922226}`. В ноутбуке для той же квартиры получено 291,62. Запрос можно повторить в [Swagger UI](http://127.0.0.1:8000/docs).

## MLflow и тесты

Для повторения экспериментов используется отдельное окружение.

```powershell
py -3.14 -m venv .venv-mlflow
.\.venv-mlflow\Scripts\python.exe -m pip install -r requirements-mlflow.txt
.\.venv-mlflow\Scripts\python.exe -m jupyterlab 03_mlflow.ipynb
```

После выполнения всех ячеек параметры и метрики сохраняются в `mlflow.db`, а обученные модели — в `mlruns/`. Результаты доступны в ноутбуке. Для просмотра в [MLflow UI](http://127.0.0.1:5000) запустите сервер в отдельном окне.

```powershell
.\.venv-mlflow\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

При каждом `push` и `pull_request` [GitHub Actions](https://github.com/mystudyanna-analyst/mlops26/actions/workflows/tests.yml) проверяет подготовку данных, Pipeline и ответы API. Для тестов не нужны Docker, ключи S3 и обучение на полной выборке.

Локально пройдены все 40 тестов. Для повторной проверки выполните команды ниже.

```powershell
py -3.14 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest -q
```

## Streamlit

```powershell
py -3.14 -m venv streamlit_app/.venv
.\streamlit_app\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\run_streamlit.cmd
```

В окружении с установленными зависимостями также работает команда `python -m streamlit run streamlit_app/app.py`.

В приложении можно сравнить распределения прогнозов за две даты. Для [готовых примеров](streamlit_app/data/) не нужны S3 и запущенный API. Для своих данных загрузите два CSV в UTF-8 со столбцом `prediction`. Для расчёта ошибок добавьте `actual_price` или `price`. Фильтры используют `room_type` и `object_id`.

Для повторной выгрузки примеров нужна та же копия данных, что и для обучения. Если `data/listings.csv` ещё нет, сохраните исходный CSV из S3 в окружении для обучения.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.mlops26.s3_data import load_listings; Path('data').mkdir(exist_ok=True); load_listings().to_csv('data/listings.csv', index=False, mode='x')"
```

Выполните `02_pipeline.ipynb` на этой копии и запустите [скрипт экспорта](streamlit_app/export_predictions.py).

```powershell
.\.venv\Scripts\python.exe -m streamlit_app.export_predictions --csv data/listings.csv --model model.pkl
```
