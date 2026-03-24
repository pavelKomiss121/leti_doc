import os

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from comparison import ensure_dir, evaluate_models, save_accuracy_bar, save_confusion_matrices, save_roc_curves


# Константы эксперимента и воспроизводимости
RANDOM_STATE = 42
TEST_SIZE = 0.30
FIGURES_DIR = "figures"
TRAIN_SIZE = 1.0 - TEST_SIZE

# Константы моделей
LOGREG_MAX_ITER = 1000
SVM_KERNEL = "linear"
SVM_ENABLE_PROBABILITY = True
RF_N_ESTIMATORS = 300
XGB_N_ESTIMATORS = 300
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 4
XGB_SUBSAMPLE = 1.0
XGB_COLSAMPLE_BYTREE = 1.0
XGB_EVAL_METRIC = "mlogloss"
XGB_VERBOSITY = 0

ROC_FILENAME = "roc_curves.png"
CONFUSION_FILENAME = "confusion_matrices.png"
ACCURACY_BAR_FILENAME = "accuracy_bar.png"

METRIC_ORDER = [
    "Accuracy",
    "Precision (macro)",
    "Recall (macro)",
    "F1-score (macro)",
    "Precision (micro)",
    "Recall (micro)",
    "F1-score (micro)",
    "ROC-AUC (OvR, macro)",
    "ROC-AUC (OvR, weighted)",
]

# Две группы колонок — чтобы таблица помещалась в отчёт/консоль без одной очень длинной строки
METRIC_GROUPS = [
    ("Основные метрики", METRIC_ORDER[:7]),
    ("ROC-AUC (OvR)", METRIC_ORDER[7:]),
]


def print_results_table(results):
    """Печатает сводную таблицу метрик в консоль (две блока по ширине)."""
    model_names = list(results.keys())
    col1 = max(len("Алгоритм"), max(len(name) for name in model_names + ["MEAN"]))
    metric_means = {metric: 0.0 for metric in METRIC_ORDER}
    for name in model_names:
        for metric in METRIC_ORDER:
            metric_means[metric] += results[name][metric]
    count = len(model_names)
    for metric in METRIC_ORDER:
        metric_means[metric] /= count

    first = True
    for title, metrics in METRIC_GROUPS:
        metric_width = max(8, max(len(m) for m in metrics))
        if not first:
            print()
        first = False
        print(title)
        header = f"{'Алгоритм':<{col1}} " + " ".join(f"{m:<{metric_width}}" for m in metrics)
        print(header)
        print("-" * len(header))
        for name in model_names:
            row = f"{name:<{col1}} " + " ".join(
                f"{results[name][metric]:<{metric_width}.4f}" for metric in metrics
            )
            print(row)
        mean_row = f"{'MEAN':<{col1}} " + " ".join(
            f"{metric_means[metric]:<{metric_width}.4f}" for metric in metrics
        )
        print(mean_row)


def main() -> None:
    print("=" * 80)
    print("ЛАБОРАТОРНАЯ РАБОТА №3: СРАВНЕНИЕ АЛГОРИТМОВ КЛАССИФИКАЦИИ (Iris)")
    print("=" * 80)

    # 1) Загрузка датасета
    iris = load_iris()
    X, y = iris.data, iris.target
    class_names = iris.target_names

    # 2) Деление на обучающую и тестовую части
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 3) Масштабирование признаков
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4) Определение моделей с параметрами из констант
    models = {
        "LogReg": LogisticRegression(max_iter=LOGREG_MAX_ITER, random_state=RANDOM_STATE),
        "SVM (linear)": SVC(kernel=SVM_KERNEL, probability=SVM_ENABLE_PROBABILITY, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE),
        "Gaussian NB": GaussianNB(),
        "XGBoost": XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS,
            learning_rate=XGB_LEARNING_RATE,
            max_depth=XGB_MAX_DEPTH,
            subsample=XGB_SUBSAMPLE,
            colsample_bytree=XGB_COLSAMPLE_BYTREE,
            objective="multi:softprob",
            eval_metric=XGB_EVAL_METRIC,
            random_state=RANDOM_STATE,
            verbosity=XGB_VERBOSITY,
        ),
    }

    # 5) Обучение, предсказания и сбор метрик
    results, y_preds, y_probas = evaluate_models(
        models=models,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        class_count=len(class_names),
    )

    # 6) Печать сводной таблицы
    print("\nСВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ:")
    print("-" * 80)
    print_results_table(results)
    print("-" * 80)

    best_model = max(results.keys(), key=lambda name: results[name]["Accuracy"])
    best_acc = results[best_model]["Accuracy"]
    print(f"Лучшая модель по Accuracy: {best_model} ({best_acc:.4f})")

    # 7) Подготовка папки и путей для визуализаций
    base_dir = os.path.dirname(os.path.abspath(__file__))
    figures_path = os.path.join(base_dir, FIGURES_DIR)
    ensure_dir(figures_path)

    roc_path = os.path.join(figures_path, ROC_FILENAME)
    cm_path = os.path.join(figures_path, CONFUSION_FILENAME)
    bar_path = os.path.join(figures_path, ACCURACY_BAR_FILENAME)

    # 8) Построение и сохранение графиков
    save_roc_curves(y_test, y_probas, class_names, roc_path)
    save_confusion_matrices(y_test, y_preds, class_names, cm_path)
    save_accuracy_bar(results, bar_path)

    print("\nСОХРАНЕННЫЕ ФАЙЛЫ:")
    print(f"- {roc_path}")
    print(f"- {cm_path}")
    print(f"- {bar_path}")


if __name__ == "__main__":
    main()
