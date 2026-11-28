# Исследование алгоритмов машинного обучения

## Лабораторные работы

- [Лабораторная № 1. Метод ближайших соседей](lab1/01_knn.ipynb)
- [Лабораторная № 2. Линейные модели](lab2/02_linear_models.ipynb)

## Данные и запуск

В каждой работе сравниваются модели scikit-learn и собственные реализации. Пояснения вынесены в текстовые ячейки.

| Задача | Данные и источник | Целевая переменная | Основная метрика |
|---|---|---|---|
| Классификация | 199 зёрен пшеницы, 7 геометрических измерений. [Wheat-Seeds](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci) | Сорт зерна, `Type` | macro-F1 |
| Регрессия | 252 участника, 13 доступных признаков после исключения плотности. [Body Fat Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/body-fat-prediction-dataset) | Доля жира в процентах, `BodyFat` | MAE, п. п. |

От каждого набора отложено 20% строк. Параметры выбираются на пяти обучающих фолдах. [Сводный ноутбук](00_comparison.ipynb) собирает результаты из папок лабораторных.

## Воспроизведение

Для запуска использован Python 3.12. Из корня распакованного проекта выполните:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Откройте ноутбук нужной работы и выполните ячейки по порядку. Затем выполните `00_comparison.ipynb` в корне. Общие CSV и разбиение `splits.csv` лежат в `data/`. Нумерация строк начинается с нуля. Результаты каждой работы записываются в её подпапку `results/`. Для запуска использован seed 42.

## Происхождение данных

- `data/seeds.csv` — файл первой версии публикации J. Caro на Kaggle. Набор основан на измерениях M. Charytanowicz, J. Niewczas, P. Kulczycki, P. Kowalski и S. Łukasik. Публикация Kaggle содержит 199 из 210 наблюдений оригинала. Лицензия первоисточника — CC BY 4.0. [Kaggle](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci) · [UCI, DOI 10.24432/C5H30K](https://archive.ics.uci.edu/dataset/236/seeds)
- `data/bodyfat.csv` — файл первой версии публикации fedesoriano на Kaggle. Измерения предоставил A. Garth Fisher, описание подготовил Roger W. Johnson. Карточка Kaggle указывает разрешение на свободное распространение данных и некоммерческое использование. [Карточка набора и сведения об авторах](https://www.kaggle.com/datasets/fedesoriano/body-fat-prediction-dataset)
