# Полное объяснение кода (`4лр_оии`)

Этот файл нужен как быстрый навигатор: где находятся ключевые части кода, какие параметры менять и как адаптировать работу под требования преподавателя.

## 1. Карта проекта

- `main.py` — основной сценарий эксперимента.
- `regression.py` — функции обучения, оценки и визуализации.
- `report.md` — отчет по лабораторной.
- `requirements.txt` — список библиотек.
- `figures/` — выходные графики.

## 2. Общий пайплайн выполнения

1. Загружается датасет `load_diabetes`.
2. Данные делятся на train/test.
3. Выполняется масштабирование признаков для линейных моделей.
4. Обучаются 5 алгоритмов регрессии.
5. Считаются `MSE`, `RMSE`, `MAE`, `R2`.
6. Определяются лучшие модели по `R2` и `RMSE`.
7. Строятся и сохраняются графики:
   - сводка метрик;
   - зависимость `MSE/R2` от `alpha` для Ridge/Lasso;
   - важность признаков по дереву и лесу;
   - фактические vs предсказанные;
   - остатки.

## 3. Константы, которые можно менять

Все ключевые параметры вынесены в константы в `main.py` и `regression.py`.

### 3.1 Константы в `main.py`

- Разбиение и воспроизводимость:
  - `RANDOM_STATE`
  - `TEST_SIZE`
- Гиперпараметры моделей:
  - `RIDGE_ALPHA`
  - `LASSO_ALPHA`
  - `LASSO_MAX_ITER`
  - `TREE_MAX_DEPTH`
  - `TREE_MIN_SAMPLES_LEAF`
  - `RF_N_ESTIMATORS`
  - `RF_MAX_DEPTH`
  - `RF_MIN_SAMPLES_LEAF`
  - `RF_N_JOBS`
- Диапазон регуляризации:
  - `REG_ALPHA_MIN_EXP`
  - `REG_ALPHA_MAX_EXP`
  - `REG_ALPHA_POINTS`
- Имена файлов графиков:
  - `METRICS_SUMMARY_PNG`
  - `REGULARIZATION_PNG`
  - `FEATURE_IMPORTANCE_PNG`
  - `ACTUAL_VS_PREDICTED_PNG`
  - `RESIDUALS_PNG`

### 3.2 Константы в `regression.py`

- Общие параметры отрисовки:
  - `FIG_DPI`
  - `GRID_ALPHA`
- Размеры фигур:
  - `METRICS_FIG_SIZE`
  - `REGULARIZATION_FIG_SIZE`
  - `IMPORTANCE_FIG_SIZE`
  - `ACTUAL_PRED_FIG_SIZE`
  - `RESIDUALS_FIG_SIZE`
- Цвета графиков:
  - `METRICS_COLORS`
  - `RIDGE_COLOR`
  - `LASSO_COLOR`
  - `SCATTER_ACTUAL_COLOR`
  - `SCATTER_PRED_COLOR`
  - `RESIDUALS_COLOR`

## 4. Что делает каждая функция

## `regression.py`

### `ensure_dir(path)`

Создает папку, если ее нет.

### `calc_regression_metrics(y_true, y_pred)`

Возвращает словарь из `MSE`, `RMSE`, `MAE`, `R2`.

### `train_and_evaluate_models(...)`

- Обучает каждую модель.
- Для линейных моделей использует масштабированные признаки.
- Для деревьев и леса использует исходные признаки.
- Возвращает:
  - `results` (метрики),
  - `predictions` (вектор предсказаний по каждой модели),
  - `fitted_models` (обученные объекты моделей).

### `print_results_table(results)`

Печатает аккуратную таблицу в консоль и строку `MEAN`.

### `plot_metrics_summary(results, output_path)`

Рисует сетку `2x2` по метрикам (`MSE`, `RMSE`, `MAE`, `R2`) для всех моделей.

### `evaluate_regularization_curves(...)`

Для списка `alpha` обучает Ridge и Lasso, сохраняет массивы `MSE` и `R2`.

### `plot_regularization_curves(alphas, reg_curves, output_path)`

Строит 2 графика с логарифмической осью `x`:

- `MSE vs alpha`
- `R2 vs alpha`

### `plot_feature_importances(tree_model, forest_model, feature_names, output_path)`

Строит важности признаков для:

- `Decision Tree`
- `Random Forest`

### `get_top_feature_idx_from_forest(forest_model)`

Возвращает индекс наиболее важного признака по `Random Forest`.

### `plot_actual_vs_predicted(...)`

Строит график фактических и предсказанных значений по одному выбранному признаку.

### `plot_residuals(...)`

Строит график остатков (`y_true - y_pred`) от предсказания.

## 5. Логика `main.py` по шагам

1. Загрузка данных и имен признаков.
2. Split train/test.
3. Масштабирование через `StandardScaler`.
4. Создание словаря моделей.
5. Вызов `train_and_evaluate_models`.
6. Печать таблицы.
7. Выбор лучшей модели:
   - по `R2` (максимум),
   - по `RMSE` (минимум).
8. Построение всех графиков.
9. Печать путей к сохраненным PNG.

## 6. Частые правки на защите

### Поменять размер тестовой выборки

В `main.py`:

- `TEST_SIZE = 0.25` (или другое значение)

### Уменьшить переобучение дерева

В `main.py`:

- уменьшить `TREE_MAX_DEPTH`;
- увеличить `TREE_MIN_SAMPLES_LEAF`.

### Ускорить случайный лес

В `main.py`:

- уменьшить `RF_N_ESTIMATORS`;
- ограничить `RF_MAX_DEPTH`.

### Расширить анализ регуляризации

В `main.py`:

- увеличить `REG_ALPHA_POINTS`;
- изменить диапазон `REG_ALPHA_MIN_EXP`, `REG_ALPHA_MAX_EXP`.

## 7. Мини-чеклист перед сдачей

1. Запустить `python main.py`.
2. Проверить таблицу метрик в консоли.
3. Проверить, что в `figures/` созданы 5 PNG.
4. Перенести фактические числа и выводы в `report.md`.
