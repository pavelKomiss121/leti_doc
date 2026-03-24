import os

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from regression import (
    ensure_dir,
    evaluate_regularization_curves,
    get_top_feature_idx_from_forest,
    plot_actual_vs_predicted,
    plot_feature_importances,
    plot_metrics_summary,
    plot_regularization_curves,
    plot_residuals,
    print_results_table,
    train_and_evaluate_models,
)

# Константы эксперимента
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Параметры моделей
RIDGE_ALPHA = 4.0
LASSO_ALPHA = 2.0
LASSO_MAX_ITER = 20000
TREE_MAX_DEPTH = 6
TREE_MIN_SAMPLES_LEAF = 5
RF_N_ESTIMATORS = 400
RF_MAX_DEPTH = 8
RF_MIN_SAMPLES_LEAF = 2
RF_N_JOBS = -1

# Параметры исследования регуляризации
REG_ALPHA_MIN_EXP = -4
REG_ALPHA_MAX_EXP = 2
REG_ALPHA_POINTS = 80

FIGURES_DIR = "figures"
METRICS_SUMMARY_PNG = "metrics_summary.png"
REGULARIZATION_PNG = "regularization_mse_r2.png"
FEATURE_IMPORTANCE_PNG = "feature_importance_tree_forest.png"
ACTUAL_VS_PREDICTED_PNG = "actual_vs_predicted_best_model.png"
RESIDUALS_PNG = "residuals_best_model.png"

# Перечень линейных моделей, которым требуется масштабирование
LINEAR_MODELS = ["Linear Regression", "Ridge", "Lasso"]


def main() -> None:
    print("=" * 80)
    print("ЛАБОРАТОРНАЯ РАБОТА №4: СРАВНЕНИЕ БАЗОВЫХ АЛГОРИТМОВ РЕГРЕССИИ")
    print("=" * 80)

    # 1) Загрузка датасета
    data = load_diabetes()
    X = data.data
    y = data.target
    feature_names = list(data.feature_names)

    print(f"\nДатасет: load_diabetes | Объектов: {X.shape[0]} | Признаков: {X.shape[1]}")

    # 2) Деление на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # 3) Масштабирование только для линейных моделей
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4) Инициализация моделей
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE),
        "Lasso": Lasso(alpha=LASSO_ALPHA, random_state=RANDOM_STATE, max_iter=LASSO_MAX_ITER),
        "Decision Tree": DecisionTreeRegressor(
            random_state=RANDOM_STATE,
            max_depth=TREE_MAX_DEPTH,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            n_jobs=RF_N_JOBS,
        ),
    }

    # 5) Обучение и оценка моделей
    results, predictions, fitted_models = train_and_evaluate_models(
        models=models,
        X_train=X_train,
        X_test=X_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        linear_model_names=LINEAR_MODELS,
    )

    print("\nСВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ:")
    print("-" * 80)
    print_results_table(results)
    print("-" * 80)

    best_by_r2 = max(results.keys(), key=lambda model_name: results[model_name]["R2"])
    best_by_rmse = min(results.keys(), key=lambda model_name: results[model_name]["RMSE"])
    print(f"Лучшая модель по R2: {best_by_r2} ({results[best_by_r2]['R2']:.4f})")
    print(f"Лучшая модель по RMSE: {best_by_rmse} ({results[best_by_rmse]['RMSE']:.4f})")

    # 6) Подготовка путей для графиков
    base_dir = os.path.dirname(os.path.abspath(__file__))
    figures_path = os.path.join(base_dir, FIGURES_DIR)
    ensure_dir(figures_path)

    metrics_path = os.path.join(figures_path, METRICS_SUMMARY_PNG)
    regularization_path = os.path.join(figures_path, REGULARIZATION_PNG)
    feature_importance_path = os.path.join(figures_path, FEATURE_IMPORTANCE_PNG)
    actual_vs_pred_path = os.path.join(figures_path, ACTUAL_VS_PREDICTED_PNG)
    residuals_path = os.path.join(figures_path, RESIDUALS_PNG)

    # 7) Сводная визуализация метрик
    plot_metrics_summary(results, metrics_path)

    # 8) Кривые регуляризации Ridge/Lasso
    reg_alphas = np.logspace(REG_ALPHA_MIN_EXP, REG_ALPHA_MAX_EXP, REG_ALPHA_POINTS)
    reg_curves = evaluate_regularization_curves(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        alphas=reg_alphas,
        random_state=RANDOM_STATE,
        lasso_max_iter=LASSO_MAX_ITER,
    )
    plot_regularization_curves(reg_alphas, reg_curves, regularization_path)

    # 9) Важность признаков по деревьям
    tree_model = fitted_models["Decision Tree"]
    forest_model = fitted_models["Random Forest"]
    plot_feature_importances(tree_model, forest_model, feature_names, feature_importance_path)

    # 10) Фактические vs Предсказанные для лучшей модели по R2
    top_feature_idx = get_top_feature_idx_from_forest(forest_model)
    top_feature_name = feature_names[top_feature_idx]
    best_pred = predictions[best_by_r2]
    plot_actual_vs_predicted(
        x_feature=X_test[:, top_feature_idx],
        y_true=y_test,
        y_pred=best_pred,
        feature_name=top_feature_name,
        model_name=best_by_r2,
        output_path=actual_vs_pred_path,
    )

    # 11) График остатков (дополнительный)
    plot_residuals(y_true=y_test, y_pred=best_pred, model_name=best_by_r2, output_path=residuals_path)

    print("\nСОХРАНЕННЫЕ ГРАФИКИ:")
    print(f"- {metrics_path}")
    print(f"- {regularization_path}")
    print(f"- {feature_importance_path}")
    print(f"- {actual_vs_pred_path}")
    print(f"- {residuals_path}")


if __name__ == "__main__":
    main()
