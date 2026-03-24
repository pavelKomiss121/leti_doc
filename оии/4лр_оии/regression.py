import math
import os
from typing import Dict, Any, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Общие константы визуализации
FIG_DPI = 180
GRID_ALPHA = 0.3

# Параметры конкретных графиков
METRICS_FIG_SIZE = (14, 10)
REGULARIZATION_FIG_SIZE = (12, 5)
IMPORTANCE_FIG_SIZE = (14, 6)
ACTUAL_PRED_FIG_SIZE = (8, 6)
RESIDUALS_FIG_SIZE = (8, 6)

# Цвета
METRICS_COLORS = ["#4C78A8", "#59A14F", "#F28E2B", "#E15759", "#B07AA1"]
RIDGE_COLOR = "#1f77b4"
LASSO_COLOR = "#d62728"
SCATTER_ACTUAL_COLOR = "#1f77b4"
SCATTER_PRED_COLOR = "#ff7f0e"
RESIDUALS_COLOR = "#2ca02c"


def ensure_dir(path: str) -> None:
    """Создает директорию, если она отсутствует."""
    os.makedirs(path, exist_ok=True)


def calc_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Считает основные метрики регрессии."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def train_and_evaluate_models(
    models: Dict[str, Any],
    X_train: np.ndarray,
    X_test: np.ndarray,
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    linear_model_names: List[str],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, Any]]:
    """Обучает модели, считает метрики, возвращает предсказания и обученные модели."""
    results: Dict[str, Dict[str, float]] = {}
    predictions: Dict[str, np.ndarray] = {}
    fitted_models: Dict[str, Any] = {}

    for model_name, model in models.items():
        reg = clone(model)
        if model_name in linear_model_names:
            reg.fit(X_train_scaled, y_train)
            y_pred = reg.predict(X_test_scaled)
        else:
            reg.fit(X_train, y_train)
            y_pred = reg.predict(X_test)

        results[model_name] = calc_regression_metrics(y_test, y_pred)
        predictions[model_name] = y_pred
        fitted_models[model_name] = reg

    return results, predictions, fitted_models


def print_results_table(results: Dict[str, Dict[str, float]]) -> None:
    """Печатает красивую сводную таблицу метрик по моделям."""
    metric_names = ["MSE", "RMSE", "MAE", "R2"]
    model_names = list(results.keys())
    name_width = max(len("Алгоритм"), max(len(m) for m in model_names + ["MEAN"]))
    metric_width = 14

    header = f"{'Алгоритм':<{name_width}} " + " ".join(f"{m:<{metric_width}}" for m in metric_names)
    print(header)
    print("-" * len(header))

    means = {metric: 0.0 for metric in metric_names}
    for model_name in model_names:
        row = f"{model_name:<{name_width}} " + " ".join(
            f"{results[model_name][metric]:<{metric_width}.4f}" for metric in metric_names
        )
        print(row)
        for metric in metric_names:
            means[metric] += results[model_name][metric]

    count = len(model_names)
    mean_row = f"{'MEAN':<{name_width}} " + " ".join(
        f"{(means[metric] / count):<{metric_width}.4f}" for metric in metric_names
    )
    print(mean_row)


def plot_metrics_summary(results: Dict[str, Dict[str, float]], output_path: str) -> None:
    """Сравнивает все модели по метрикам на одном полотне 2x2."""
    model_names = list(results.keys())
    metric_names = ["MSE", "RMSE", "MAE", "R2"]
    fig, axes = plt.subplots(2, 2, figsize=METRICS_FIG_SIZE)
    axes = axes.ravel()
    x = np.arange(len(model_names))

    for idx, metric in enumerate(metric_names):
        ax = axes[idx]
        values = [results[name][metric] for name in model_names]
        bars = ax.bar(x, values, color=METRICS_COLORS[: len(model_names)], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=25, ha="right")
        ax.set_title(f"Сравнение по метрике {metric}")
        ax.grid(axis="y", alpha=GRID_ALPHA)
        ax.set_ylabel(metric)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, height, f"{height:.2f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def evaluate_regularization_curves(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    alphas: np.ndarray,
    random_state: int,
    lasso_max_iter: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Считает MSE и R2 в зависимости от alpha для Ridge и Lasso."""
    ridge_mse, ridge_r2 = [], []
    lasso_mse, lasso_r2 = [], []

    for alpha in alphas:
        ridge = Ridge(alpha=float(alpha), random_state=random_state)
        ridge.fit(X_train_scaled, y_train)
        ridge_pred = ridge.predict(X_test_scaled)
        ridge_mse.append(mean_squared_error(y_test, ridge_pred))
        ridge_r2.append(r2_score(y_test, ridge_pred))

        lasso = Lasso(alpha=float(alpha), random_state=random_state, max_iter=lasso_max_iter)
        lasso.fit(X_train_scaled, y_train)
        lasso_pred = lasso.predict(X_test_scaled)
        lasso_mse.append(mean_squared_error(y_test, lasso_pred))
        lasso_r2.append(r2_score(y_test, lasso_pred))

    return {
        "Ridge": {"MSE": np.array(ridge_mse), "R2": np.array(ridge_r2)},
        "Lasso": {"MSE": np.array(lasso_mse), "R2": np.array(lasso_r2)},
    }


def plot_regularization_curves(
    alphas: np.ndarray,
    reg_curves: Dict[str, Dict[str, np.ndarray]],
    output_path: str,
) -> None:
    """Строит зависимость MSE и R2 от alpha (логарифмическая шкала по X)."""
    fig, axes = plt.subplots(1, 2, figsize=REGULARIZATION_FIG_SIZE)

    axes[0].plot(alphas, reg_curves["Ridge"]["MSE"], label="Ridge", color=RIDGE_COLOR, linewidth=2)
    axes[0].plot(alphas, reg_curves["Lasso"]["MSE"], label="Lasso", color=LASSO_COLOR, linewidth=2)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("alpha (log scale)")
    axes[0].set_ylabel("MSE")
    axes[0].set_title("MSE vs alpha")
    axes[0].grid(alpha=GRID_ALPHA)
    axes[0].legend()

    axes[1].plot(alphas, reg_curves["Ridge"]["R2"], label="Ridge", color=RIDGE_COLOR, linewidth=2)
    axes[1].plot(alphas, reg_curves["Lasso"]["R2"], label="Lasso", color=LASSO_COLOR, linewidth=2)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("alpha (log scale)")
    axes[1].set_ylabel("R2")
    axes[1].set_title("R2 vs alpha")
    axes[1].grid(alpha=GRID_ALPHA)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importances(
    tree_model: Any,
    forest_model: Any,
    feature_names: List[str],
    output_path: str,
) -> None:
    """Строит важность признаков для Decision Tree и Random Forest."""
    tree_importances = tree_model.feature_importances_
    forest_importances = forest_model.feature_importances_
    indices = np.arange(len(feature_names))

    fig, axes = plt.subplots(1, 2, figsize=IMPORTANCE_FIG_SIZE)

    axes[0].bar(indices, tree_importances, color="#4C78A8")
    axes[0].set_xticks(indices)
    axes[0].set_xticklabels(feature_names, rotation=30, ha="right")
    axes[0].set_title("Decision Tree: важность признаков")
    axes[0].set_ylabel("Важность")
    axes[0].grid(axis="y", alpha=GRID_ALPHA)

    axes[1].bar(indices, forest_importances, color="#59A14F")
    axes[1].set_xticks(indices)
    axes[1].set_xticklabels(feature_names, rotation=30, ha="right")
    axes[1].set_title("Random Forest: важность признаков")
    axes[1].set_ylabel("Важность")
    axes[1].grid(axis="y", alpha=GRID_ALPHA)

    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def get_top_feature_idx_from_forest(forest_model: Any) -> int:
    """Возвращает индекс самого важного признака по Random Forest."""
    return int(np.argmax(forest_model.feature_importances_))


def plot_actual_vs_predicted(
    x_feature: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_name: str,
    model_name: str,
    output_path: str,
) -> None:
    """Строит график фактических и предсказанных значений по одному признаку."""
    sort_idx = np.argsort(x_feature)
    x_sorted = x_feature[sort_idx]
    y_true_sorted = y_true[sort_idx]
    y_pred_sorted = y_pred[sort_idx]

    plt.figure(figsize=ACTUAL_PRED_FIG_SIZE)
    plt.scatter(x_sorted, y_true_sorted, alpha=0.75, color=SCATTER_ACTUAL_COLOR, label="Фактические")
    plt.scatter(x_sorted, y_pred_sorted, alpha=0.75, color=SCATTER_PRED_COLOR, label="Предсказанные")
    plt.xlabel(feature_name)
    plt.ylabel("Целевая переменная")
    plt.title(f"Фактические vs Предсказанные ({model_name})")
    plt.grid(alpha=GRID_ALPHA)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, output_path: str) -> None:
    """Строит график остатков для выбранной модели."""
    residuals = y_true - y_pred
    plt.figure(figsize=RESIDUALS_FIG_SIZE)
    plt.scatter(y_pred, residuals, alpha=0.75, color=RESIDUALS_COLOR)
    plt.axhline(y=0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Предсказанные значения")
    plt.ylabel("Остатки (y_true - y_pred)")
    plt.title(f"График остатков ({model_name})")
    plt.grid(alpha=GRID_ALPHA)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
