# mlops26

Учебный проект по прогнозированию цены объявлений Inside Airbnb. В ДЗ №1 входят загрузка данных из S3, подготовка признаков, обучение и сохранение sklearn Pipeline, а также запуск обучения и API в Docker. ДЗ №2 охватывает регистрацию экспериментов, тесты, GitHub Actions и анализ предсказаний в Streamlit.

## Данные

Подготовленный CSV хранится в Yandex Object Storage по адресу `s3://mlops26-course-bucket/prepared/train.csv`. Целевая переменная — `price` (цена предложения). Выборки для обучения и оценки разделяются по `listing_id`, чтобы одно объявление не попало в обе выборки.

Рабочий процесс: чтение CSV → очистка и разделение выборок → обучение и оценка sklearn Pipeline → сохранение `model.pkl` → передача модели через Docker volume в FastAPI → прогноз через `POST /predict`.

## Структура проекта

| Путь | Назначение |
| --- | --- |
| `README.md` | Описание проекта и инструкции по запуску |
| `.gitignore` | Исключения для локальных файлов |
| `.env.example` | Шаблон параметров подключения к S3 |
| `src/mlops26/` | Загрузка данных, подготовка признаков и обучение модели |
| `api/` | Сервис FastAPI |
| `tests/` | Тесты подготовки данных, модели и API |
| `.github/workflows/` | Автоматические проверки GitHub Actions |
| `streamlit_app/` | Приложение для анализа предсказаний |

Каталоги с кодом появляются в Pull Requests соответствующих этапов.

## Подготовка окружения

Понадобятся Git и Python. В PowerShell выполните:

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

Команды подготовки окружения приведены выше. Команды установки зависимостей, обучения модели и запуска FastAPI, Docker и Streamlit добавляются вместе с реализацией соответствующих этапов.

```bash
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\src\mlops26\s3_data.py
```

## Работа с ветками

Ветка по умолчанию — `main`. Каждый этап выполняется в отдельной ветке и оформляется отдельным Pull Request в `main`.
