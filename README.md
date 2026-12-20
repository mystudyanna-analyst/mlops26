# Стоимость аренды жилья в Лондоне

На данных Inside Airbnb я обучила модель прогнозировать цену аренды по району, типу жилья, числу спальных мест и другим характеристикам. Целевая переменная `price` — цена в объявлении.

В данных за март, июнь и сентябрь 2026 года одни и те же объявления встречались несколько раз. Я удалила 960 полных дубликатов, а записи за разные даты сохранила. Осталось 19 191 наблюдение по 8 986 объявлениям. Выборку разделила по `listing_id`, чтобы все записи об одной квартире попадали либо в обучение, либо в тест.

## Результаты

В [01_training.ipynb](01_training.ipynb) я сравнила четыре модели по средней абсолютной ошибке на пяти фолдах GroupKFold. Модели обучала на логарифме цены, а ошибки считала в исходной шкале. Лучший результат у HistGradientBoostingRegressor — MAE 88,495 против 147,123 у прогноза по медиане.

На 3 892 строках тестовой выборки MAE составила 90,771, RMSE — 345,475, R² — 0,242. Особенно часто модель недооценивала дорогое жильё. В 70 из 74 случаев с ценой от 1 000 прогноз оказался ниже цены в объявлении. На эти 74 наблюдения пришлось 91,2% суммы квадратов ошибок.

В [MLflow](03_mlflow.ipynb) я проверила ещё несколько вариантов случайного леса и бустинга. По кросс-валидации лучший результат дала L2-регуляризация. На тесте MAE снизилась всего на 0,08%, а RMSE выросла, поэтому в API я оставила исходную модель.

В июне ошибка была выше, чем в марте и сентябре. Я повторила расчёт для 815 объявлений, которые есть во всех трёх выгрузках. На одних и тех же объектах MAE в июне тоже оказалась выше — 104,77 против 88,37 в марте и 86,21 в сентябре. Трёх дат мало, чтобы судить о сезонности.

## Запуск

Команды для PowerShell и Python 3.14. После клонирования выполняйте их из корня проекта.

```powershell
git clone https://github.com/mystudyanna-analyst/mlops26.git
cd mlops26
```

Чтобы посмотреть прогнозы в [Streamlit](streamlit_app/app.py), достаточно [готовых CSV](streamlit_app/data/). Доступ к S3 и запуск Docker не нужны.

```powershell
py -3.14 -m venv streamlit_app/.venv
.\streamlit_app\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\run_streamlit.cmd
```

В окружении с установленными зависимостями приложение также запускается командой `python -m streamlit run streamlit_app/app.py`.

В приложении можно выбрать две даты или загрузить два своих CSV в UTF-8. Для сравнения прогнозов нужен столбец `prediction`, для расчёта ошибок — ещё и `actual_price` или `price`. Фильтры используют `room_type` и `object_id`.

Для обучения установите зависимости и создайте файл настроек.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab
Copy-Item .env.example .env
```

Исходный файл хранится в Yandex Object Storage по адресу `s3://mlops26-course-bucket/prepared/listings.csv`. В [шаблоне](.env.example) уже указаны `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_KEY` и `AWS_DEFAULT_REGION`. В локальном `.env` заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.

Первая команда проверяет доступ к S3 и столбцы CSV, вторая открывает JupyterLab.

```powershell
.\.venv\Scripts\python.exe .\src\mlops26\s3_data.py
.\.venv\Scripts\python.exe -m jupyterlab
```

Все ноутбуки читают `data/listings.csv`, если он есть, иначе [загружают данные из S3](src/mlops26/s3_data.py). В каждом ноутбуке выполняйте ячейки сверху вниз. [02_pipeline.ipynb](02_pipeline.ipynb) заново обучает модель, сохраняет обработку признаков и модель в `model.pkl` и проверяет совпадение прогнозов после загрузки.

Чтобы заново подготовить примеры для Streamlit, сначала сохраните исходный CSV, если его ещё нет.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.mlops26.s3_data import load_listings; Path('data').mkdir(exist_ok=True); load_listings().to_csv('data/listings.csv', index=False, mode='x')"
```

Затем выполните `02_pipeline.ipynb` на этой копии и [выгрузите прогнозы](streamlit_app/export_predictions.py).

```powershell
.\.venv\Scripts\python.exe -m streamlit_app.export_predictions --csv data/listings.csv --model model.pkl
```

Для запуска [обучения](src/mlops26/train.py) и [API](api/main.py) в Docker нужны заполненный `.env` и Docker Compose. Контейнер `train` всегда читает данные из S3. После успешного обучения `api` загружает `model.pkl` из общего тома [model_artifacts](compose.yaml).

```powershell
docker compose up --build
```

Для запуска только обучения используйте `docker compose up --build --exit-code-from train train`.

Пример запроса для квартиры в Вестминстере. Выполните его во втором окне PowerShell после запуска API.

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

Для этого запроса [Swagger UI](http://127.0.0.1:8000/docs) вернул [ответ](https://github.com/user-attachments/assets/9aeea27b-223c-43c4-ae0e-e9e80410bf7a) `{"prediction": 291.6241176922226}`. В ноутбуке для той же квартиры получилось 291,62.

Для повторения восьми экспериментов в [03_mlflow.ipynb](03_mlflow.ipynb) создайте отдельное окружение.

```powershell
py -3.14 -m venv .venv-mlflow
.\.venv-mlflow\Scripts\python.exe -m pip install -r requirements-mlflow.txt
.\.venv-mlflow\Scripts\python.exe -m jupyterlab 03_mlflow.ipynb
```

Ноутбук сохраняет параметры и метрики в `mlflow.db`, а модели — в `mlruns/`. Результаты есть в самом ноутбуке. Для просмотра в [MLflow UI](http://127.0.0.1:5000) запустите сервер в отдельном окне.

```powershell
.\.venv-mlflow\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

[Тесты](tests/) проверяют подготовку данных, Pipeline и `POST /predict` без доступа к S3 и Docker. [GitHub Actions](.github/workflows/tests.yml) запускает их при `push` и `pull_request`. Для локального запуска всех 40 тестов выполните команды ниже.

```powershell
py -3.14 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest -q
```
