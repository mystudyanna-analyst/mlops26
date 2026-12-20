# Стоимость аренды жилья в Лондоне

В этом проекте я оцениваю стоимость аренды по характеристикам жилья. Для обучения взяла объявления Inside Airbnb по Лондону. Целевая переменная `price` — цена, которую указал владелец. По какой цене жильё в итоге сдали, из этих данных узнать нельзя.

## Данные

В исходном файле 20 151 строка за три даты 2026 года. После удаления 960 полных дубликатов осталось 19 191 наблюдение по 8 986 объявлениям.

У 6 310 объявлений есть данные за несколько дат. Если случайно разделить строки, модель может, например, обучиться на мартовском объявлении, а в тесте получить его июньскую версию.

Поэтому я разделила выборку по `listing_id` с помощью `GroupShuffleSplit` (`test_size=0.2`, `random_state=42`). В обучение попали 7 188 объявлений (15 299 строк), в тест — 1 798 объявлений (3 892 строки).

## Обучение

В [01_training.ipynb](01_training.ipynb) я сравнила четыре модели. Из 13 столбцов исключила цену, идентификатор объявления и дату выгрузки.

В [коде обучения](src/mlops26/train.py) обработка признаков собрана в `ColumnTransformer`. Пропуски в семи числовых признаках я заполняла медианами, в трёх категориальных — значением `__missing__`. Категории кодировала через `OneHotEncoder(handle_unknown="ignore")`. Для Ridge добавила `StandardScaler`.

Самая низкая цена в выборке — 4,32, самая высокая — 23 686. Дорогие объекты я оставила и обучала модели на логарифме цены, чтобы уменьшить их влияние. Для этого в Pipeline использовала `TransformedTargetRegressor` с `np.log` и `np.exp`. Ошибки считала уже после возврата к исходной шкале.

Для сравнения взяла среднюю абсолютную ошибку (MAE) на пяти фолдах `GroupKFold` по объявлениям. На каждом фолде Pipeline обучался только на его тренировочной части. В таблице приведены средние значения метрик на валидации.

| Модель | MAE | RMSE | R² |
|---|---:|---:|---:|
| DummyRegressor (медиана) | 147,123 | 426,975 | −0,039 |
| Ridge | 96,160 | 385,505 | 0,196 |
| RandomForestRegressor | 90,771 | 373,837 | 0,254 |
| HistGradientBoostingRegressor | 88,495 | 371,935 | 0,268 |

У градиентного бустинга MAE оказалась на 39,85% ниже, чем у простого прогноза по медиане. На тесте у бустинга MAE составила 90,771, RMSE — 345,475, R² — 0,242.

Медиана абсолютной ошибки на тесте оказалась заметно ниже средней (38,03 против 90,77). Чтобы понять, откуда такая разница, я отдельно посмотрела на дорогие объекты. В 70 из 74 случаев с ценой от 1 000 прогноз оказался ниже цены в объявлении. На эти 74 строки пришлось 91,2% суммы квадратов ошибок.

В [02_pipeline.ipynb](02_pipeline.ipynb) я сохранила обработку признаков и модель в одном файле `model.pkl` через `pickle`. После загрузки прогнозы совпали с исходными для всех 3 892 строк теста. Для квартиры в Вестминстере из [примера запроса](#docker-и-api) модель вернула 291,62.

## Эксперименты в MLflow

В [03_mlflow.ipynb](03_mlflow.ipynb) я проверила, удастся ли снизить ошибку за счёт настройки параметров. На тех же разбиениях сравнила три варианта случайного леса и пять вариантов бустинга. В таблице оставила базовую модель и два варианта с наименьшей MAE на кросс-валидации и на тесте.

| Вариант | MAE (CV) | MAE (test) | RMSE (test) | R² (test) |
|---|---:|---:|---:|---:|
| Базовая модель | 88,4950 | 90,7707 | 345,4749 | 0,2421 |
| L2-регуляризация, коэффициент 1 | 88,1500 | 90,6986 | 346,0225 | 0,2397 |
| 200 итераций | 89,0621 | 89,5924 | 344,0364 | 0,2484 |

На тесте меньше всего ошибалась модель с 200 итерациями. На кросс-валидации у неё MAE оказалась даже выше, чем у базовой модели. Параметры я выбирала по кросс-валидации, где лучший результат показала модель с L2-регуляризацией (`hgb_l2`).

На тесте L2-регуляризация снизила MAE всего на 0,08%, а RMSE немного выросла. В API я оставила базовую модель.

## Прогнозы по датам

В [Streamlit](#streamlit) я сравнила прогнозы базовой модели за март, июнь и сентябрь. Для этого разделила тестовую выборку по датам выгрузки. Все три даты встречаются и в обучении, поэтому оценить по ним точность прогноза на будущие месяцы нельзя.

| Дата | Строк | Медиана прогноза | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| 21.03.2026 | 1 177 | 180,86 | 85,130 | 281,370 | 0,274 |
| 19.06.2026 | 1 387 | 177,29 | 100,362 | 383,213 | 0,236 |
| 17.09.2026 | 1 328 | 179,17 | 85,752 | 355,312 | 0,227 |
| Все даты | 3 892 | 179,00 | 90,771 | 345,475 | 0,242 |

В июне MAE составила 100,36 против 85,13 в марте и 85,75 в сентябре. Состав объявлений в каждом месяце разный, поэтому я повторила расчёт для 815 объявлений, которые есть во всех трёх выгрузках. На них ошибка в июне тоже оказалась выше — 104,77 против 88,37 в марте и 86,21 в сентябре. По трём датам судить о сезонности пока рано.

## Запуск

Команды для PowerShell и Python 3.14. После клонирования все команды выполняются из корня проекта.

```powershell
git clone https://github.com/mystudyanna-analyst/mlops26.git
cd mlops26
```

Для просмотра готовых прогнозов можно сразу перейти к [Streamlit](#streamlit).

### Данные и ноутбуки

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab
Copy-Item .env.example .env
```

В [шаблоне](.env.example) уже указаны `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_KEY` и `AWS_DEFAULT_REGION`. Для доступа к `s3://mlops26-course-bucket/prepared/listings.csv` в Yandex Object Storage укажите в локальном `.env` свои `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Файл `.env` исключён из Git и сборки Docker.

Ноутбуки сначала ищут `data/listings.csv`. Если локальной копии нет, [модуль загрузки](src/mlops26/s3_data.py) читает CSV из S3 через `boto3`. Команда ниже проверяет доступ к S3 и состав столбцов CSV.

```powershell
.\.venv\Scripts\python.exe .\src\mlops26\s3_data.py
```

Для запуска `01_training.ipynb` и `02_pipeline.ipynb` откройте JupyterLab. В каждом ноутбуке выполните ячейки сверху вниз. Их можно запускать независимо друг от друга.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

### Docker и API

Для запуска нужны Docker Compose и заполненный файл `.env`. В Windows я использовала Docker Desktop в режиме Linux-контейнеров.

```powershell
docker compose up --build
```

По настройкам [compose.yaml](compose.yaml) сервис `train` всегда читает данные из S3, обучает модели и сохраняет выбранный Pipeline в `/artifacts/model.pkl`. После завершения `train` с кодом 0 [FastAPI](api/main.py) загружает модель из общего тома `model_artifacts`. Для запуска только обучения используйте `docker compose up --build --exit-code-from train train`.

Пример запроса для квартиры в Вестминстере. Его можно выполнить во втором окне PowerShell или передать те же данные в [Swagger UI](http://127.0.0.1:8000/docs). Все десять полей обязательны. Для пропуска передайте `null` в JSON или `$null` в PowerShell.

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

[Ответ API](https://github.com/user-attachments/assets/9aeea27b-223c-43c4-ae0e-e9e80410bf7a) — `{"prediction": 291.6241176922226}`. В Docker на Python 3.12 и в ноутбуке на Python 3.14 прогноз совпал до сотых, а метрики на тесте — до трёх знаков после запятой.

### MLflow

```powershell
py -3.14 -m venv .venv-mlflow
.\.venv-mlflow\Scripts\python.exe -m pip install -r requirements-mlflow.txt
.\.venv-mlflow\Scripts\python.exe -m jupyterlab 03_mlflow.ipynb
```

После выполнения всех ячеек параметры и метрики сохраняются в `mlflow.db`, а обученные Pipeline — в `mlruns/`. Запуски `airbnb-random-forest` и `airbnb-hgb` можно посмотреть в [MLflow UI](http://127.0.0.1:5000), запустив сервер в отдельном окне.

```powershell
.\.venv-mlflow\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

### Тесты

```powershell
py -3.14 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m pytest -q
```

В [тестах](tests/) проверяются чтение и очистка данных, разбиение по объявлениям, преобразования признаков, сохранение Pipeline и ответы `POST /predict`. Вместо обращения к S3 используется mock, запросы к API выполняются через `TestClient`. Docker не нужен.

Локально прошли все 40 тестов. [GitHub Actions](.github/workflows/tests.yml) запускает их при `push` и `pull_request`.

### Streamlit

```powershell
py -3.14 -m venv streamlit_app/.venv
.\streamlit_app\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\run_streamlit.cmd
```

[Приложение](streamlit_app/app.py) работает с [готовыми CSV](streamlit_app/data/) без S3, модели и API. В окружении с установленными зависимостями его также можно запустить командой `python -m streamlit run streamlit_app/app.py`.

Выберите две даты, чтобы сравнить распределения прогнозов на гистограмме и диаграмме размаха. Можно выбрать тип жилья и оставить только общие объявления. Например, в марте и сентябре встречаются одни и те же 837 объявлений.

Для своих данных загрузите два CSV в UTF-8 с разделителем `,` или `;`. Обязателен только столбец `prediction`. Для расчёта метрик добавьте `actual_price` или `price`, для фильтра по типу жилья — `room_type`. Для сравнения одних и тех же объявлений нужен `object_id`, одинаковый для одного объекта в обе даты и уникальный внутри файла.

### Повторная выгрузка прогнозов

Для обучения и [экспорта](streamlit_app/export_predictions.py) нужна одна и та же копия данных. Если `data/listings.csv` ещё нет, сохраните его из S3 в окружении для обучения. Команда не перезаписывает существующий файл.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.mlops26.s3_data import load_listings; Path('data').mkdir(exist_ok=True); load_listings().to_csv('data/listings.csv', index=False, mode='x')"
```

Выполните `02_pipeline.ipynb` с этой копией данных, затем обновите примеры в `streamlit_app/data/` с помощью полученного `model.pkl`.

```powershell
.\.venv\Scripts\python.exe -m streamlit_app.export_predictions --csv data/listings.csv --model model.pkl
```
