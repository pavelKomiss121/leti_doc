import os
import math
from typing import Dict, Any, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

ROC_FIG_SIZE = (10, 7)
CONFUSION_FIG_SIZE = (12, 10)
ACCURACY_FIG_SIZE = (9, 5)
FIG_DPI = 180

ROC_INTERP_POINTS = 500
ROC_CURVE_LINEWIDTH = 2
RANDOM_LINE_WIDTH = 1

CONFUSION_MAX_COLS = 3
CONFUSION_SUPTITLE_SIZE = 14

ACCURACY_BAR_COLORS = ["#4C78A8", "#59A14F", "#F28E2B", "#E15759"]
ACCURACY_Y_MAX = 1.05
ACCURACY_LABEL_OFFSET = 0.015


def evaluate_models(
    models: Dict[str, Any],
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    class_count: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Обучает модели и возвращает метрики, предсказания и вероятности."""
    results: Dict[str, Dict[str, float]] = {}
    y_preds: Dict[str, np.ndarray] = {}
    y_probas: Dict[str, np.ndarray] = {}

    y_test_bin = label_binarize(y_test, classes=np.arange(class_count))

    for name, model in models.items():
        clf = clone(model)
        clf.fit(X_train_scaled, y_train)

        y_pred = clf.predict(X_test_scaled)
        y_preds[name] = y_pred

        if hasattr(clf, "predict_proba"):
            y_score = clf.predict_proba(X_test_scaled)
        elif hasattr(clf, "decision_function"):
            # Запасной вариант: преобразуем decision_function в псевдовероятности.
            scores = clf.decision_function(X_test_scaled)
            exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            y_score = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        else:
            raise ValueError(f"Модель '{name}' не поддерживает вероятности/оценки.")

        y_probas[name] = y_score

        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision (macro)": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "F1-score (macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
            "Precision (micro)": precision_score(y_test, y_pred, average="micro", zero_division=0),
            "Recall (micro)": recall_score(y_test, y_pred, average="micro", zero_division=0),
            "F1-score (micro)": f1_score(y_test, y_pred, average="micro", zero_division=0),
            "ROC-AUC (OvR, macro)": roc_auc_score(
                y_test_bin, y_score, average="macro", multi_class="ovr"
            ),
            "ROC-AUC (OvR, weighted)": roc_auc_score(
                y_test_bin, y_score, average="weighted", multi_class="ovr"
            ),
        }

    return results, y_preds, y_probas


def save_roc_curves(
    y_test: np.ndarray,
    y_probas: Dict[str, np.ndarray],
    class_names: np.ndarray,
    output_path: str,
) -> None:
    """Строит и сохраняет ROC-кривые (macro OvR) для всех моделей."""
    n_classes = len(class_names)
    y_test_bin = label_binarize(y_test, classes=np.arange(n_classes))

    plt.figure(figsize=ROC_FIG_SIZE)
    for model_name, y_score in y_probas.items():
        fpr_points = np.linspace(0, 1, ROC_INTERP_POINTS)
        interp_tprs = []

        for class_idx in range(n_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, class_idx], y_score[:, class_idx])
            interp_tpr = np.interp(fpr_points, fpr, tpr)
            interp_tpr[0] = 0.0
            interp_tprs.append(interp_tpr)

        mean_tpr = np.mean(interp_tprs, axis=0)
        mean_tpr[-1] = 1.0
        auc_macro = roc_auc_score(y_test_bin, y_score, average="macro", multi_class="ovr")

        plt.plot(
            fpr_points,
            mean_tpr,
            linewidth=ROC_CURVE_LINEWIDTH,
            label=f"{model_name} (AUC={auc_macro:.3f})",
        )

    plt.plot([0, 1], [0, 1], "k--", linewidth=RANDOM_LINE_WIDTH, label="Случайный классификатор")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-кривые (macro OvR) для классификаторов")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def save_confusion_matrices(
    y_test: np.ndarray,
    y_preds: Dict[str, np.ndarray],
    class_names: np.ndarray,
    output_path: str,
) -> None:
    """Строит и сохраняет матрицы ошибок для всех моделей на одном полотне."""
    model_names = list(y_preds.keys())
    cols = min(CONFUSION_MAX_COLS, max(1, len(model_names)))
    rows = math.ceil(len(model_names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=CONFUSION_FIG_SIZE)
    axes = np.atleast_1d(axes).ravel()

    for idx, model_name in enumerate(model_names):
        cm = confusion_matrix(y_test, y_preds[model_name], labels=np.arange(len(class_names)))
        ax = axes[idx]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Истинный класс")
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_yticklabels(class_names)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(len(model_names), rows * cols):
        axes[idx].axis("off")

    fig.suptitle("Матрицы ошибок для всех классификаторов", fontsize=CONFUSION_SUPTITLE_SIZE)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def save_accuracy_bar(results: Dict[str, Dict[str, float]], output_path: str) -> None:
    """Строит и сохраняет столбчатую диаграмму сравнения Accuracy."""
    pairs = sorted(
        ((name, metrics["Accuracy"]) for name, metrics in results.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    names = [p[0] for p in pairs]
    values = [p[1] for p in pairs]
    plt.figure(figsize=ACCURACY_FIG_SIZE)
    bars = plt.bar(names, values, color=ACCURACY_BAR_COLORS)
    plt.ylim(0.0, ACCURACY_Y_MAX)
    plt.ylabel("Accuracy")
    plt.title("Сравнение точности (Accuracy) классификаторов")
    plt.grid(axis="y", alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + ACCURACY_LABEL_OFFSET,
            f"{height:.3f}",
            ha="center",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def ensure_dir(path: str) -> None:
    """Создает директорию, если она еще не существует."""
    os.makedirs(path, exist_ok=True)
