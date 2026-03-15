# main.py
# Лабораторная работа №2: Многоклассовый классификатор (Softmax)

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '1lr'))
from mymulticlass import mylearn_multiclass, mypredict_multiclass, mypredict_proba_multiclass
from sklearn.datasets import load_iris, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

# Параметры обучения и отрисовки
K = 3                    # число классов
ETA = 0.1                # шаг обучения (Iris)
T = 5000                 # итераций (Iris)
ETA_WINE = 0.1           # шаг обучения (Wine)
T_WINE = 10000           # итераций (Wine)
SKLEARN_MAX_ITER = 1000  # max_iter у LogisticRegression
SKLEARN_RANDOM_STATE = 42  # для воспроизводимости
FIGURES_DIR = "figures"  # папка для картинок
FIG_DPI = 150            # dpi при сохранении
FIG_SIZE_GRID = (15, 10)  # размер сетки 2x3
FIG_SIZE_SINGLE = (6, 5)  # размер одного графика
FIG_SIZE_CONFIDENCE = (12, 5)  # размер фигуры с уверенностью
FIG_SIZE_3D = (10, 8)  # размер 3D графика


def plot_decision_regions_2d(X_2d, y, predict_fn, title, ax, scaler=None):
    """Рисует области решений по 2 признакам (contourf + точки)."""
    if scaler is not None:
        x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
        y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                             np.arange(y_min, y_max, 0.02))
        grid_flat = np.c_[xx.ravel(), yy.ravel()]
        grid_scaled = scaler.transform(grid_flat)
        Z = predict_fn(grid_scaled)
    else:
        x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
        y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                             np.arange(y_min, y_max, 0.02))
        grid_flat = np.c_[xx.ravel(), yy.ravel()]
        Z = predict_fn(grid_flat)
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu, levels=np.arange(-0.5, 3.5, 1))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap=plt.cm.RdYlBu,
                        edgecolors='black', linewidth=1, s=50)
    ax.set_title(title)
    ax.legend(*scatter.legend_elements(), title="Классы")
    ax.grid(True, alpha=0.3)
    return ax


def plot_projection_2d(X_2d, y_pred, title, ax, xlabel, ylabel):
    """Точки в 2D, цвет = предсказанный класс."""
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_pred, cmap=plt.cm.RdYlBu,
                        edgecolors='black', linewidth=1, s=50, vmin=0, vmax=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(*scatter.legend_elements(), title="Классы")
    ax.grid(True, alpha=0.3)
    return ax


def plot_decision_regions_2d_embed(X_full, y, predict_fn, scaler, title, ax,
                                    axis_indices, xlabel, ylabel):
    """Области решений: сетка по двум осям, остальные признаки = средние по выборке."""
    i, j = axis_indices
    x_min, x_max = X_full[:, i].min() - 0.5, X_full[:, i].max() + 0.5
    y_min, y_max = X_full[:, j].min() - 0.5, X_full[:, j].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    n_features = X_full.shape[1]
    means = np.mean(X_full, axis=0)
    grid_full = np.tile(means, (xx.ravel().shape[0], 1))
    grid_full[:, i] = xx.ravel()
    grid_full[:, j] = yy.ravel()
    grid_scaled = scaler.transform(grid_full)
    Z = predict_fn(grid_scaled)
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu, levels=np.arange(-0.5, 3.5, 1))
    scatter = ax.scatter(X_full[:, i], X_full[:, j], c=y, cmap=plt.cm.RdYlBu,
                         edgecolors='black', linewidth=1, s=50)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(*scatter.legend_elements(), title="Классы")
    ax.grid(True, alpha=0.3)
    return ax


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred) * 100


if __name__ == '__main__':
    print("=" * 70)
    print("ЛАБОРАТОРНАЯ РАБОТА №2: Многоклассовый классификатор (Softmax)")
    print("=" * 70)

    # Iris
    data_iris = load_iris()
    X_iris = data_iris.data
    y_iris = data_iris.target
    fnames_iris = data_iris.feature_names

    # по 2 признакам (лепесток)
    X_iris_2 = X_iris[:, 2:4]
    scaler_iris_2 = StandardScaler()
    X_iris_2_scaled = scaler_iris_2.fit_transform(X_iris_2)
    ytarget = y_iris

    W_iris_2 = mylearn_multiclass(X_iris_2_scaled, ytarget, K, eta=ETA, T=T)
    ypred_iris_2 = mypredict_multiclass(W_iris_2, X_iris_2_scaled)
    acc_iris_2 = accuracy(ytarget, ypred_iris_2)
    print(f"\nIris (2 признака), наша модель: точность {acc_iris_2:.2f}%")

    scaler_iris_4 = StandardScaler()
    X_iris_4_scaled = scaler_iris_4.fit_transform(X_iris)
    W_iris_4 = mylearn_multiclass(X_iris_4_scaled, ytarget, K, eta=ETA, T=T)
    ypred_iris_4 = mypredict_multiclass(W_iris_4, X_iris_4_scaled)
    acc_iris_4 = accuracy(ytarget, ypred_iris_4)
    print(f"Iris (4 признака), наша модель: точность {acc_iris_4:.2f}%")

    # для сравнения — sklearn
    lr_iris_2 = LogisticRegression(max_iter=SKLEARN_MAX_ITER, random_state=SKLEARN_RANDOM_STATE)
    lr_iris_2.fit(X_iris_2_scaled, ytarget)
    ypred_sk_iris_2 = lr_iris_2.predict(X_iris_2_scaled)
    acc_sk_iris_2 = accuracy(ytarget, ypred_sk_iris_2)
    print(f"Iris (2 признака), sklearn: точность {acc_sk_iris_2:.2f}%")

    lr_iris_4 = LogisticRegression(max_iter=SKLEARN_MAX_ITER, random_state=SKLEARN_RANDOM_STATE)
    lr_iris_4.fit(X_iris_4_scaled, ytarget)
    ypred_sk_iris_4 = lr_iris_4.predict(X_iris_4_scaled)
    acc_sk_iris_4 = accuracy(ytarget, ypred_sk_iris_4)
    print(f"Iris (4 признака), sklearn: точность {acc_sk_iris_4:.2f}%")

    # Wine
    data_wine = load_wine()
    X_wine = data_wine.data
    y_wine = data_wine.target
    fnames_wine = list(data_wine.feature_names)
    idx_proline = fnames_wine.index('proline')
    idx_hue = fnames_wine.index('hue')
    X_wine_2d = X_wine[:, [idx_hue, idx_proline]]  # hue и proline для картинки

    scaler_wine = StandardScaler()
    X_wine_scaled = scaler_wine.fit_transform(X_wine)

    W_wine = mylearn_multiclass(X_wine_scaled, y_wine, K, eta=ETA_WINE, T=T_WINE)
    ypred_wine = mypredict_multiclass(W_wine, X_wine_scaled)
    acc_wine = accuracy(y_wine, ypred_wine)
    print(f"Wine (13 признаков), наша модель: точность {acc_wine:.2f}%")

    lr_wine = LogisticRegression(max_iter=SKLEARN_MAX_ITER, random_state=SKLEARN_RANDOM_STATE)
    lr_wine.fit(X_wine_scaled, y_wine)
    ypred_sk_wine = lr_wine.predict(X_wine_scaled)
    acc_sk_wine = accuracy(y_wine, ypred_sk_wine)
    print(f"Wine (13 признаков), sklearn: точность {acc_sk_wine:.2f}%")

    # сетка 2x3
    fig, axes = plt.subplots(2, 3, figsize=FIG_SIZE_GRID)

    def predict_our_iris_2(X_scaled):
        return mypredict_multiclass(W_iris_2, X_scaled)

    def predict_sk_iris_2(X_scaled):
        return lr_iris_2.predict(X_scaled)

    def predict_our_iris_4(X_scaled):
        return mypredict_multiclass(W_iris_4, X_scaled)

    def predict_sk_iris_4(X_scaled):
        return lr_iris_4.predict(X_scaled)

    def predict_our_wine(X_scaled):
        return mypredict_multiclass(W_wine, X_scaled)

    def predict_sk_wine(X_scaled):
        return lr_wine.predict(X_scaled)

    plot_decision_regions_2d(
        X_iris_2, ytarget, predict_our_iris_2,
        f"Наша модель (Iris, 2 пр.)\nТочность: {acc_iris_2:.2f}%",
        axes[0, 0], scaler=scaler_iris_2
    )
    axes[0, 0].set_xlabel("Длина лепестка (cm)")
    axes[0, 0].set_ylabel("Ширина лепестка (cm)")

    plot_decision_regions_2d_embed(
        X_iris, ytarget, predict_our_iris_4, scaler_iris_4,
        f"Наша модель (Iris, 4 пр.)\nТочность: {acc_iris_4:.2f}%",
        axes[0, 1], axis_indices=(2, 3),
        xlabel="Длина лепестка (cm)", ylabel="Ширина лепестка (cm)"
    )

    plot_decision_regions_2d_embed(
        X_wine, y_wine, predict_our_wine, scaler_wine,
        f"Наша модель (Wine)\nТочность: {acc_wine:.2f}%",
        axes[0, 2], axis_indices=(idx_hue, idx_proline),
        xlabel="Hue", ylabel="Proline"
    )

    plot_decision_regions_2d(
        X_iris_2, ytarget, predict_sk_iris_2,
        f"Sklearn (Iris, 2 пр.)\nТочность: {acc_sk_iris_2:.2f}%",
        axes[1, 0], scaler=scaler_iris_2
    )
    axes[1, 0].set_xlabel("Длина лепестка (cm)")
    axes[1, 0].set_ylabel("Ширина лепестка (cm)")

    plot_decision_regions_2d_embed(
        X_iris, ytarget, predict_sk_iris_4, scaler_iris_4,
        f"Sklearn (Iris, 4 пр.)\nТочность: {acc_sk_iris_4:.2f}%",
        axes[1, 1], axis_indices=(2, 3),
        xlabel="Длина лепестка (cm)", ylabel="Ширина лепестка (cm)"
    )

    plot_decision_regions_2d_embed(
        X_wine, y_wine, predict_sk_wine, scaler_wine,
        f"Sklearn (Wine)\nТочность: {acc_sk_wine:.2f}%",
        axes[1, 2], axis_indices=(idx_hue, idx_proline),
        xlabel="Hue", ylabel="Proline"
    )

    plt.tight_layout()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    figures_dir = os.path.join(base_dir, FIGURES_DIR)
    os.makedirs(figures_dir, exist_ok=True)
    fig.savefig(os.path.join(figures_dir, "classification_iris_wine.png"),
                dpi=FIG_DPI, bbox_inches="tight")

    # по одному файлу на каждый график
    for idx, name in enumerate(['iris_2d_our', 'iris_4d_our', 'wine_our', 'iris_2d_sk', 'iris_4d_sk', 'wine_sk']):
        fig_i, ax_i = plt.subplots(figsize=FIG_SIZE_SINGLE)
        ax_i.set_position([0.12, 0.12, 0.85, 0.85])
        if idx == 0:
            plot_decision_regions_2d(X_iris_2, ytarget, predict_our_iris_2,
                f"Наша модель (Iris, 2 пр.)\nТочность: {acc_iris_2:.2f}%", ax_i, scaler=scaler_iris_2)
            ax_i.set_xlabel("Длина лепестка (cm)")
            ax_i.set_ylabel("Ширина лепестка (cm)")
        elif idx == 1:
            plot_decision_regions_2d_embed(X_iris, ytarget, predict_our_iris_4, scaler_iris_4,
                f"Наша модель (Iris, 4 пр.)\nТочность: {acc_iris_4:.2f}%", ax_i, axis_indices=(2, 3),
                xlabel="Длина лепестка (cm)", ylabel="Ширина лепестка (cm)")
        elif idx == 2:
            plot_decision_regions_2d_embed(X_wine, y_wine, predict_our_wine, scaler_wine,
                f"Наша модель (Wine)\nТочность: {acc_wine:.2f}%", ax_i, axis_indices=(idx_hue, idx_proline),
                xlabel="Hue", ylabel="Proline")
        elif idx == 3:
            plot_decision_regions_2d(X_iris_2, ytarget, predict_sk_iris_2,
                f"Sklearn (Iris, 2 пр.)\nТочность: {acc_sk_iris_2:.2f}%", ax_i, scaler=scaler_iris_2)
            ax_i.set_xlabel("Длина лепестка (cm)")
            ax_i.set_ylabel("Ширина лепестка (cm)")
        elif idx == 4:
            plot_decision_regions_2d_embed(X_iris, ytarget, predict_sk_iris_4, scaler_iris_4,
                f"Sklearn (Iris, 4 пр.)\nТочность: {acc_sk_iris_4:.2f}%", ax_i, axis_indices=(2, 3),
                xlabel="Длина лепестка (cm)", ylabel="Ширина лепестка (cm)")
        else:
            plot_decision_regions_2d_embed(X_wine, y_wine, predict_sk_wine, scaler_wine,
                f"Sklearn (Wine)\nТочность: {acc_sk_wine:.2f}%", ax_i, axis_indices=(idx_hue, idx_proline),
                xlabel="Hue", ylabel="Proline")
        fig_i.savefig(os.path.join(figures_dir, f"{name}.png"), dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig_i)

    # уверенность модели (max P по классам)
    proba_our = mypredict_proba_multiclass(W_iris_2, X_iris_2_scaled)
    confidence_our = np.max(proba_our, axis=1)
    proba_sk = lr_iris_2.predict_proba(X_iris_2_scaled)
    confidence_sk = np.max(proba_sk, axis=1)

    fig_conf, axes_conf = plt.subplots(1, 2, figsize=FIG_SIZE_CONFIDENCE)
    for ax_c, conf, title in [(axes_conf[0], confidence_our, "Наша модель (Iris, 2 пр.)"),
                               (axes_conf[1], confidence_sk, "Sklearn (Iris, 2 пр.)")]:
        sc = ax_c.scatter(X_iris_2[:, 0], X_iris_2[:, 1], c=conf, cmap='viridis',
                          edgecolors='black', linewidth=0.5, s=50, vmin=0, vmax=1)
        ax_c.set_xlabel("Длина лепестка (cm)")
        ax_c.set_ylabel("Ширина лепестка (cm)")
        ax_c.set_title(title)
        plt.colorbar(sc, ax=ax_c, label="Уверенность (max P)")
        ax_c.grid(True, alpha=0.3)
    fig_conf.tight_layout()
    fig_conf.savefig(os.path.join(figures_dir, "confidence_iris_2d.png"), dpi=FIG_DPI, bbox_inches="tight")

    # уверенность для Iris при 4 признаках в 3D: 3 оси (признаки) + цвет = max P
    proba_our_4 = mypredict_proba_multiclass(W_iris_4, X_iris_4_scaled)
    confidence_our_4 = np.max(proba_our_4, axis=1)
    proba_sk_4 = lr_iris_4.predict_proba(X_iris_4_scaled)
    confidence_sk_4 = np.max(proba_sk_4, axis=1)
    fig_conf_4 = plt.figure(figsize=(FIG_SIZE_3D[0] * 1.8, FIG_SIZE_3D[1]))
    ax_conf_our = fig_conf_4.add_subplot(121, projection='3d')
    ax_conf_sk = fig_conf_4.add_subplot(122, projection='3d')
    for ax_c, conf, title in [(ax_conf_our, confidence_our_4, "Наша модель (Iris, 4 пр.)"),
                               (ax_conf_sk, confidence_sk_4, "Sklearn (Iris, 4 пр.)")]:
        sc = ax_c.scatter(
            X_iris[:, 0], X_iris[:, 2], X_iris[:, 3],
            c=conf, cmap='viridis', edgecolors='black', linewidth=0.5, s=40, vmin=0, vmax=1
        )
        ax_c.set_xlabel("Длина чашелистика (cm)")
        ax_c.set_ylabel("Длина лепестка (cm)")
        ax_c.set_zlabel("Ширина лепестка (cm)")
        ax_c.set_title(title)
        plt.colorbar(sc, ax=ax_c, label="Уверенность (max P)", shrink=0.6)
    fig_conf_4.tight_layout()
    fig_conf_4.savefig(os.path.join(figures_dir, "confidence_iris_4d.png"), dpi=FIG_DPI, bbox_inches="tight")

    # 3D scatter для Iris (4 признака): 3 оси + цвет = класс (наша модель и sklearn)
    # Оси: длина чашелистика (0), длина лепестка (2), ширина лепестка (3)
    fig_3d = plt.figure(figsize=(FIG_SIZE_3D[0] * 1.8, FIG_SIZE_3D[1]))
    ax_3d_our = fig_3d.add_subplot(121, projection='3d')
    ax_3d_sk = fig_3d.add_subplot(122, projection='3d')
    for ax_3d, title, acc in [
        (ax_3d_our, "Наша модель (Iris, 4 пр.)", acc_iris_4),
        (ax_3d_sk, "Sklearn (Iris, 4 пр.)", acc_sk_iris_4),
    ]:
        sc = ax_3d.scatter(
            X_iris[:, 0], X_iris[:, 2], X_iris[:, 3],
            c=ytarget, cmap=plt.cm.RdYlBu, edgecolors='black', linewidth=0.5, s=40
        )
        ax_3d.set_xlabel("Длина чашелистика (cm)")
        ax_3d.set_ylabel("Длина лепестка (cm)")
        ax_3d.set_zlabel("Ширина лепестка (cm)")
        ax_3d.set_title(f"{title}\nТочность: {acc:.2f}%")
        plt.colorbar(sc, ax=ax_3d, label="Класс", shrink=0.6)
    fig_3d.tight_layout()
    fig_3d.savefig(os.path.join(figures_dir, "iris_4d_3d_scatter.png"), dpi=FIG_DPI, bbox_inches="tight")

    plt.show()

    print("\n" + "=" * 70)
    print("СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
    print("=" * 70)
    print(f"{'Метод':<25} {'Iris (2 пр.)':<15} {'Iris (4 пр.)':<15} {'Wine':<15}")
    print("-" * 70)
    print(f"{'Наша модель (Softmax)':<25} {acc_iris_2:<15.2f} {acc_iris_4:<15.2f} {acc_wine:<15.2f}")
    print(f"{'Sklearn (multinomial)':<25} {acc_sk_iris_2:<15.2f} {acc_sk_iris_4:<15.2f} {acc_sk_wine:<15.2f}")
