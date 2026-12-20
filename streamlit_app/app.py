"""Сравнение прогнозов цены аренды на двух выборках."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


DATA = Path(__file__).parent / "data"
NAMES = ["Базовая", "Новая"]
COLORS = ["#5248BC", "#008577"]
ROOMS = {
    "Entire home/apt": "Жильё целиком",
    "Private room": "Отдельная комната",
    "Shared room": "Общая комната",
    "Hotel room": "Номер в отеле",
}


def number(x, digits=2):
    if pd.isna(x):
        return "—"
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")


def read_sample(source, name):
    """Читаем числа с десятичной точкой или запятой, сохраняем ведущие нули ID."""
    try:
        source.seek(0)
        header = source.readline().decode("utf-8-sig")
        source.seek(0)
        sep = ";" if ";" in header else ","
        columns = [c.strip() for c in next(csv.reader([header], delimiter=sep))]
        frame = pd.read_csv(source, sep=sep, dtype=str, encoding="utf-8-sig")
    except (ValueError, csv.Error, StopIteration) as error:
        raise ValueError(f"{name} выборка. Проверьте формат CSV и кодировку UTF-8.") from error
    if len(set(columns)) != len(columns) or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(f"{name} выборка. Проверьте разделитель и названия столбцов.")
    frame.columns = frame.columns.str.strip()
    if "prediction" not in frame:
        raise ValueError(f"{name} выборка. Нужен столбец prediction.")
    if "price" in frame and "actual_price" not in frame:
        frame = frame.rename(columns={"price": "actual_price"})
    for column in ["prediction", "actual_price"]:
        if column in frame:
            values = frame[column].str.strip().str.replace(",", ".", regex=False)
            frame[column] = pd.to_numeric(values, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    if "object_id" in frame:
        frame["object_id"] = frame["object_id"].str.strip().replace("", np.nan)
    valid = frame.dropna(subset=["prediction"])
    if valid.empty:
        raise ValueError(f"{name} выборка. Нет числовых прогнозов.")
    if len(frame) > len(valid):
        st.warning(f"{name} выборка. Пропущено строк без корректного прогноза — {len(frame) - len(valid)}.")
    return valid


def get_samples():
    mode = st.sidebar.radio("Источник данных", ["Примеры из ДЗ1", "Загрузить CSV"])
    files = sorted(DATA.glob("????-??-??.csv"))
    with st.sidebar:
        if mode == "Примеры из ДЗ1":
            if len(files) < 2:
                st.error("Выберите загрузку CSV или добавьте два файла в папку data.")
                st.stop()
            labels = {pd.Timestamp(p.stem).strftime("%d.%m.%Y"): p for p in files}
            base = st.selectbox("Базовая выборка", list(labels))
            other = [date for date in labels if date != base]
            new = st.selectbox("Новая выборка", other, index=len(other) - 1)
            dates = [base, new]
            frames = [pd.read_csv(labels[d]) for d in dates]
            source = "Inside Airbnb · HistGradientBoostingRegressor · Тестовая выборка ДЗ1"
        else:
            st.caption("CSV в UTF-8 с разделителем «,» или «;». Нужен столбец prediction. Для оценки качества добавьте actual_price или price.")
            uploads = [st.file_uploader(f"{name} выборка", type="csv") for name in NAMES]
            dates = [f.name if f else "" for f in uploads]
            source = "Прогнозы из загруженных CSV"
        with st.expander("Скачать примеры CSV"):
            for path in files:
                st.download_button(path.name, path.read_bytes(), path.name, "text/csv", on_click="ignore")
    if mode == "Загрузить CSV":
        if any(f is None for f in uploads):
            st.info("Загрузите два CSV в боковой панели. Для проверки можно скачать файлы примеров.")
            st.stop()
        try:
            frames = [read_sample(f, name) for name, f in zip(NAMES, uploads)]
        except ValueError as error:
            st.error(str(error))
            st.stop()
    st.caption(source)
    return frames, dates


def filter_samples(frames):
    with st.sidebar:
        if all("room_type" in f for f in frames):
            types = sorted(set.intersection(*(set(f.room_type.dropna()) for f in frames)))
            room = st.selectbox("Тип жилья", [None] + types,
                                format_func=lambda r: ROOMS.get(r, r or "Все типы"))
            if room:
                frames = [f[f.room_type == room] for f in frames]
        if all("object_id" in f for f in frames):
            if all(f.object_id.is_unique and f.object_id.notna().all() for f in frames):
                common = set(frames[0].object_id) & set(frames[1].object_id)
                paired = st.checkbox("Только общие объявления", disabled=not common)
                st.caption(f"Совпадений по object_id — {number(len(common), 0)}.")
                if paired and common:
                    frames = [f[f.object_id.isin(common)] for f in frames]
            else:
                st.caption("Сравнение общих объявлений доступно при уникальных и заполненных object_id.")
    return frames


def statistics(x):
    return {"Объектов": len(x), "Среднее": x.mean(), "Медиана": x.median(),
            "90-й процентиль": x.quantile(.9), "Минимум": x.min(),
            "25-й процентиль": x.quantile(.25), "75-й процентиль": x.quantile(.75),
            "Максимум": x.max(), "Стандартное отклонение": x.std()}


def quality(frame):
    if "actual_price" not in frame:
        return None
    labeled = frame.dropna(subset=["actual_price"])
    if labeled.empty:
        return None
    y = labeled.actual_price
    error = labeled.prediction - y
    total = ((y - y.mean()) ** 2).sum()
    return {"С ценой": len(y), "MAE": error.abs().mean(),
            "RMSE": np.sqrt((error ** 2).mean()),
            "R²": 1 - (error ** 2).sum() / total if total > 0 else np.nan}


def histogram(samples, full):
    # Одни и те же границы интервалов для обеих выборок.
    values = pd.concat(samples)
    low, high = values.min(), values.max()
    cutoff = values.quantile(.98)
    tail = not full and low < cutoff < high
    if low == high:
        low, high = low - .5, high + .5
    edges = np.linspace(low, cutoff if tail else high, 16)
    if tail:
        edges = np.append(edges, np.inf)
    fig = go.Figure()
    for x, name, color in zip(samples, NAMES, COLORS):
        counts, _ = np.histogram(x, bins=edges)
        labels = [f"{a:.2f} – {b:.2f}" if np.isfinite(b) else f"≥ {a:.2f}"
                  for a, b in zip(edges, edges[1:])]
        fig.add_bar(x=list(range(len(counts))), y=100 * counts / len(x), name=name,
                    marker_color=color, customdata=labels,
                    hovertemplate="%{customdata}<br>%{y:.2f}%<extra>%{fullData.name}</extra>")
    ticks = list(range(0, len(edges)-1, 3))
    fig.update_xaxes(tickvals=ticks, ticktext=[f"{edges[i]:.4g}" for i in ticks],
                     title="Нижняя граница интервала")
    fig.update_yaxes(ticksuffix="%", rangemode="tozero")
    if tail:
        st.caption(f"Последняя группа объединяет прогнозы от {number(cutoff)} и выше.")
    else:
        st.caption("Весь диапазон прогнозов разбит на 15 равных интервалов.")
    return fig


def boxplot(samples):
    fig = go.Figure()
    for x, name, color in zip(samples, NAMES, COLORS):
        p10, q1, median, q3, p90 = x.quantile([.1, .25, .5, .75, .9])
        fig.add_box(name=name, orientation="h", q1=[q1], median=[median], q3=[q3],
                    lowerfence=[p10], upperfence=[p90], marker_color=color, showlegend=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Прогноз цены")
    return fig


def chart(fig):
    fig.update_layout(height=280, margin=dict(l=0, r=10, t=34, b=0),
                      legend=dict(orientation="h", y=1.03, yanchor="bottom"),
                      hoverlabel=dict(namelength=-1))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def main():
    st.set_page_config(page_title="Прогнозы аренды", layout="wide")
    st.sidebar.header("Выборки")
    st.title("Прогноз цены аренды")
    frames, dates = get_samples()
    frames = filter_samples(frames)
    samples = [f.prediction for f in frames]
    stats = pd.DataFrame([statistics(x) for x in samples], index=NAMES).T

    with st.container(horizontal=True):
        st.badge("Базовая · " + dates[0], color="violet")
        st.badge("Новая · " + dates[1], color="green")
    for col, (metric, row) in zip(st.columns(4), stats.iloc[:4].iterrows()):
        base, new = row
        digits = 0 if metric == "Объектов" else 2
        diff = new - base
        delta = ("+" if diff > 0 else "") + number(diff, digits)
        col.metric(metric, number(new, digits), f"{delta}  к базе", border=True,
                   delta_color="off", delta_arrow="off")
    st.caption("Показатели новой выборки и их разница с базовой. Цены указаны в единицах исходных данных.")

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.subheader("Распределение прогнозов")
        area = st.container()
        full = st.checkbox("Показать всю шкалу")
        with area:
            chart(histogram(samples, full))
    with right.container(border=True):
        st.subheader("Разброс цен")
        st.caption("В прямоугольнике — 50% прогнозов между квартилями. Черта отмечает медиану.")
        chart(boxplot(samples))
        st.caption("Края усов — 10-й и 90-й процентили.")

    st.subheader("Сравнение выборок")
    stats["Разница"] = stats["Новая"] - stats["Базовая"]
    table = stats.map(number)
    table.loc["Объектов"] = stats.loc["Объектов"].map(lambda v: number(v, 0))
    st.dataframe(table, width="stretch", height="content")
    scores = [quality(f) for f in frames]
    if any(scores):
        st.subheader("Качество прогнозов")
        results = pd.DataFrame([s or {} for s in scores], index=NAMES)
        results["Объектов"] = [len(f) for f in frames]
        results = results[["Объектов", "С ценой", "MAE", "RMSE", "R²"]]
        results["С ценой"] = results["С ценой"].fillna(0).astype(int)
        st.dataframe(results.round(3), width="stretch")
        if (results["R²"] < 0).any():
            st.info("Отрицательный R² означает, что на этой выборке постоянный прогноз, равный средней фактической цене, дал бы меньшую сумму квадратов ошибок.")
        st.caption("MAE — средняя абсолютная ошибка, RMSE — корень из средней квадратичной ошибки. Чем они меньше, тем точнее прогнозы. R² не определён для одинаковых цен. В расчёт входят только строки с известной ценой.")
    else:
        st.info("Фактических цен нет. По распределению прогнозов нельзя судить о точности модели.")


if __name__ == "__main__":
    main()
