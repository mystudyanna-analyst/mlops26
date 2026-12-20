# mlops26

Учебный проект по прогнозированию цены объявлений Inside Airbnb. В ДЗ №1 входят загрузка данных из S3, подготовка признаков, обучение и сохранение sklearn Pipeline, а также запуск обучения и API в Docker. ДЗ №2 охватывает регистрацию экспериментов, тесты, GitHub Actions и анализ предсказаний в Streamlit. В этой версии опубликованы эксперименты, тесты и автоматическая проверка.

## Данные

Подготовленный CSV хранится в Yandex Object Storage по адресу `s3://mlops26-course-bucket/prepared/listings.csv`. Целевая переменная — `price` (цена предложения). Выборки для обучения и оценки разделяются по `listing_id`, чтобы одно объявление не попало в обе выборки.

Перед разбиением удаляем только полные повторы строк по всем столбцам, включая дату наблюдения. В исходном срезе из 20 151 строки исключено 960 повторов. Осталось 19 191 наблюдение для 8 986 объявлений. В train попало 15 299 строк, в test — 3 892.

Обучаем модели на натуральном логарифме цены. Для этого в Pipeline включён `TransformedTargetRegressor` с функциями `np.log` и `np.exp`. Цена должна быть положительной и конечной. Метод `predict` возвращает цену в исходных единицах. Кросс-валидация, тестирование и API используют эту же шкалу.

Рабочий процесс: чтение CSV → очистка и разделение выборок → обучение и оценка sklearn Pipeline → сохранение `model.pkl` → передача модели через Docker volume в FastAPI → прогноз через `POST /predict`.

## Структура проекта

| Путь | Назначение |
| --- | --- |
| `README.md` | Описание проекта и инструкции по запуску |
| `.gitignore` | Исключения для локальных файлов |
| `.dockerignore` | Исключения из контекста сборки Docker |
| `.env.example` | Шаблон параметров подключения к S3 |
| [01_training.ipynb](01_training.ipynb) | Подготовка данных, сравнение моделей и оценка на test |
| [02_pipeline.ipynb](02_pipeline.ipynb) | Сохранение Pipeline и проверка прогнозов после загрузки |
| [03_mlflow.ipynb](03_mlflow.ipynb) | Сравнение RandomForestRegressor и HistGradientBoostingRegressor в MLflow |
| `requirements.txt` | Зависимости для обучения модели |
| `requirements-api.txt` | Версии FastAPI и Uvicorn для контейнера API и тестов |
| `requirements-dev.txt` | Зависимости для тестирования |
| `pytest.ini` | Настройки pytest |
| `requirements-mlflow.txt` | Зависимости для запуска ноутбука |
| `src/mlops26/` | Загрузка данных, подготовка признаков и обучение модели |
| `Dockerfile.train` | Образ для пакетного обучения |
| `Dockerfile.api` | Образ FastAPI с теми же версиями библиотек для Pipeline |
| `compose.yaml` | Сервисы обучения и API, общий том для модели |
| `api/` | Сервис FastAPI |
| `tests/` | Тесты подготовки данных, модели и API |
| `.github/workflows/` | Автоматические проверки GitHub Actions |

## Подготовка окружения

Для локального запуска понадобятся Git и Python 3.12–3.14. Сохранённые результаты получены на Python 3.14.0, pandas 2.3.3 и scikit-learn 1.8.0. Для запуска контейнеров понадобится Docker Compose.

Версии библиотек обучения закреплены в `requirements.txt`. Этот файл используется в образе обучения и подключается в окружениях тестов и MLflow. Образ API наследует библиотеки обучения и устанавливает пакеты из `requirements-api.txt`. В Docker используется Python 3.12, в GitHub Actions — 3.14.

В PowerShell выполните:

```powershell
git clone https://github.com/mystudyanna-analyst/mlops26.git
cd mlops26
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

В Bash на Linux или macOS выполните:

```bash
git clone https://github.com/mystudyanna-analyst/mlops26.git
cd mlops26
python3 -m venv .venv
source .venv/bin/activate
cp .env.example .env
```

## Настройка S3

| Переменная | Значение |
| --- | --- |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `AWS_ACCESS_KEY_ID` | Идентификатор ключа доступа для чтения объекта |
| `AWS_SECRET_ACCESS_KEY` | Секретный ключ доступа |

Заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в локальном файле `.env`. В репозитории хранится только шаблон `.env.example` с пустыми полями для ключей.

## Запуск

### Локальная проверка чтения S3

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\src\mlops26\s3_data.py
```

Проверка читает только заголовок CSV. Ожидаются 13 столбцов в любом порядке. Три служебных поля — `listing_id`, `snapshot_date` и `price`. Остальные десять совпадают с полями запроса к API. При отсутствии столбца, повторе имени или появлении лишнего поля обработка останавливается. Это исключает случайное попадание новых столбцов в модель. Для локального файла та же проверка выполняется в `prepare_listings`.

### Ноутбуки ДЗ1

Из корня проекта в PowerShell выполните

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab
```

Сначала откройте [01_training.ipynb](01_training.ipynb) для сравнения моделей, затем [02_pipeline.ipynb](02_pipeline.ipynb) для проверки сериализации. В каждом ноутбуке выполните ячейки сверху вниз. Ноутбуки независимы. Второй заново обучает модель и записывает `model.pkl` в корень проекта.

Все три ноутбука сначала ищут `data/listings.csv`. Если локальной копии нет, данные загружаются из S3. Пакетное обучение в Docker всегда читает данные из S3.

### Результаты обучения

Сравниваем модели по средней MAE на пяти фолдах GroupKFold с группировкой по `listing_id`. В таблице приведены средние значения метрик на валидационных частях фолдов.

| Модель | MAE | RMSE | R² |
|---|---:|---:|---:|
| DummyRegressor (медиана) | 147,123 | 426,975 | −0,039 |
| Ridge | 96,160 | 385,505 | 0,196 |
| RandomForestRegressor | 90,771 | 373,837 | 0,254 |
| **HistGradientBoostingRegressor** | **88,495** | **371,935** | **0,268** |

На отложенной выборке из 3 892 строк у HistGradientBoostingRegressor получены MAE 90,771, RMSE 345,475 и R² 0,242. Прогнозы до и после загрузки Pipeline совпали для всех строк test.

### Пакетное обучение в Docker

Запустите Docker Desktop с Linux-контейнерами и откройте PowerShell в корне проекта. Заполните локальный `.env` по шаблону `.env.example`. Compose передаёт эти переменные сервису `train` при запуске. Файл `.env` исключён из Git и из контекста сборки Docker.

```powershell
docker compose config --quiet
docker compose up --build --exit-code-from train train
$LASTEXITCODE
docker compose ps -a train
```

Сервис выполняет `src/mlops26/train.py`: читает CSV из S3, проводит предобработку, сравнивает модели, оценивает победителя на test и сохраняет `/artifacts/model.pkl`. При успешном завершении PowerShell выводит код `0`, а `docker compose ps -a train` показывает `Exited (0)`.

Артефакт сохраняется в именованном томе `model_artifacts`. Проверка наличия файла в томе без повторного обучения:

```powershell
docker compose run --rm --no-deps train python -c "from pathlib import Path; p = Path('/artifacts/model.pkl'); assert p.is_file() and p.stat().st_size > 0; print(p)"
```

### Запуск обучения и API

Выполните из корня проекта с настроенным локальным `.env`:

```powershell
docker compose up --build
```

Compose запускает `train` и ждёт завершения с кодом `0`. Затем `api` загружает `/artifacts/model.pkl` при старте. Том `model_artifacts` подключён к API в режиме чтения. Образ API использует образ обучения как основу, поэтому Pipeline загружается с теми же версиями Python и библиотек.

Когда API запустится, откройте второе окно PowerShell и отправьте запрос:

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

Ответ содержит числовое поле `prediction`. Для этого примера в Вестминстере модель из `02_pipeline.ipynb` дала прогноз 291,62. Передавайте все десять полей с признаками. Для пропущенного значения используйте JSON `null`, в PowerShell это `$null`. Схема запроса доступна по адресу `http://127.0.0.1:8000/docs`.

#### Проверка в Docker Desktop

В журналах видны сохранение `model.pkl`, запуск API и ответ `200 OK` на `POST /predict`.

![Журналы обучения и успешного запроса POST /predict в Docker Desktop](https://github.com/user-attachments/assets/41c634f6-4c17-4c5f-874e-89011daad014)

## Эксперименты в MLflow

В [03_mlflow.ipynb](03_mlflow.ipynb) сохранены результаты восьми запусков. В эксперименте `airbnb-random-forest` сравниваются три варианта случайного леса. В эксперименте `airbnb-hgb` воспроизводится результат HistGradientBoostingRegressor из ДЗ1 и по отдельности проверяется влияние числа итераций, скорости обучения, ограничения числа листьев и L2-регуляризации.

Для повторного расчёта настройте `.env` по инструкции выше. Проверьте, что `S3_KEY=prepared/listings.csv`. Если уже есть выгрузка этого объекта, её можно поместить в `data/listings.csv`. При наличии локального файла ноутбук читает его без обращения к S3.

Команды для отдельного окружения в PowerShell из корня проекта (Python 3.14):

```powershell
py -3.14 -m venv .venv-mlflow
.\.venv-mlflow\Scripts\python.exe -m pip install -r requirements-mlflow.txt
.\.venv-mlflow\Scripts\python.exe -m jupyterlab 03_mlflow.ipynb
```

Выполните все ячейки сверху вниз. Ноутбук заново обучает Pipeline, поэтому предварительно запускать Docker и ноутбуки ДЗ1 не требуется. Метрики и параметры сохраняются в `mlflow.db`, а Pipeline каждого запуска — в `mlruns/`. В итоговую таблицу входят восемь запусков текущего расчёта. Их идентификаторы позволяют исключить результаты предыдущих запусков.

Для выбора параметров используется средняя MAE на пяти групповых разбиениях train. На test рассчитываются MAE, RMSE и R². Все снимки одного объявления попадают в одну выборку.

Минимальная средняя MAE на кросс-валидации у `hgb_l2` с коэффициентом L2-регуляризации 1. На test наименьшая MAE у `hgb_iter_200`. Для выбора конфигурации используем только результаты кросс-валидации.

| Вариант | MAE (CV) | MAE (test) | RMSE (test) | R² (test) |
|---|---:|---:|---:|---:|
| Базовая модель ДЗ1 (`hgb_baseline`) | 88,4950 | 90,7707 | 345,4749 | 0,2421 |
| Кандидат (`hgb_l2`) | 88,1500 | 90,6986 | 346,0225 | 0,2397 |

Тестовая MAE снизилась на 0,08%, при этом RMSE выросла. Устойчивость улучшения ещё предстоит проверить. Эксперименты в MLflow не заменяют модель в API. Сервис `train` самостоятельно выбирает и обучает модель по процедуре ДЗ1, затем передаёт её в API через общий том.

Для просмотра запусков выполните из корня проекта в PowerShell

```powershell
.\.venv-mlflow\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

Откройте [интерфейс MLflow](http://127.0.0.1:5000) и выберите эксперимент `airbnb-random-forest` или `airbnb-hgb`.

## Тестирование

Запустите тесты из корня проекта в отдельном окружении. Команды для PowerShell:

```powershell
py -3.14 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
pytest
```

В тестах используются два снимка пяти объявлений. Чтение из S3 имитируется с помощью mock. Для проверки Pipeline и API используются две модели — случайный лес из пяти деревьев и HistGradientBoostingRegressor с десятью итерациями. Для бустинга минимальный размер листа уменьшен до двух наблюдений. FastAPI загружает модель из временной папки pytest. Ключи S3, Docker и сохранённая модель из ДЗ1 не требуются.

| Файл | Что проверяют тесты |
|---|---|
| `tests/test_data.py` | Чтение CSV, схема из 13 столбцов, полные дубликаты, допустимые цены, состав признаков и разделение по объявлениям |
| `tests/test_pipeline.py` | Преобразование цены и возврат к исходной шкале, обработка пропусков и новых категорий, число прогнозов и их совпадение после загрузки модели |
| `tests/test_api.py` | Совпадение полей API с признаками модели, ответ `POST /predict`, совпадение с прогнозом Pipeline и ошибка 422 при отсутствии признака |

## Автоматический запуск тестов

[GitHub Actions](https://github.com/mystudyanna-analyst/mlops26/actions) запускает тесты при каждом push, а также при открытии и обновлении Pull Request. Настройки находятся в [tests.yml](.github/workflows/tests.yml).

Задание `tests` выполняется на Ubuntu с Python 3.14. После установки зависимостей из `requirements-dev.txt` выполняется команда `python -m pytest -v`. Docker, доступ к S3 и предварительное обучение модели не требуются.

Чтобы проверить результат, откройте вкладку **Actions**, выберите **Tests** и нужный запуск. В задании **tests** раскройте шаг **Run pytest**. В конце журнала указано, сколько проверок прошло успешно.

## Работа с ветками

Ветка по умолчанию — `main`. Каждый этап выполняется в отдельной ветке и оформляется отдельным Pull Request в `main`.
