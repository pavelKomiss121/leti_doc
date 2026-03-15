# mymulticlass.py
# Лабораторная работа №2: Многоклассовый классификатор (Softmax / мультиномиальная регрессия)

import numpy as np


def softmax(z):
    """
    Устойчивая функция softmax.
    Input: logits z, форма (m, K) — m объектов, K классов
    Output: вероятности по классам, сумма по оси классов = 1
    """
    z_stable = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_stable)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def one_hot(y, K):
    """
    One-hot кодировка меток.
    Input: y — вектор меток (m,) со значениями 0..K-1
    Output: матрица (m, K)
    """
    m = y.shape[0]
    Y = np.zeros((m, K))
    Y[np.arange(m), y] = 1
    return Y


def mylearn_multiclass(X, y, K, eta=0.1, T=5000):
    """
    Обучение многоклассового классификатора (Softmax) градиентным спуском.
    Input:
        X — матрица признаков (m, n)
        y — вектор меток (m,) со значениями 0..K-1
        K — число классов
        eta — скорость обучения
        T — число итераций
    Output:
        W — матрица весов (K, n+1)
    """
    m, n = X.shape
    X_bias = np.hstack((np.ones((m, 1)), X))
    Y_onehot = one_hot(y, K)

    # W: (K, n+1), каждый класс — строка весов
    W = np.zeros((K, n + 1))

    for _ in range(T):
        # Z = X_bias @ W.T  -> (m, K)
        Z = X_bias @ W.T
        P = softmax(Z)
        # Градиент кросс-энтропии по W: (P - Y_onehot).T @ X_bias / m
        grad = (P - Y_onehot).T @ X_bias / m
        W -= eta * grad

    return W


def mypredict_multiclass(W, X):
    """
    Предсказание классов.
    Input:
        W — матрица весов (K, n+1)
        X — матрица признаков (k, n)
    Output:
        предсказанные классы (k,) — индексы 0..K-1
    """
    k = X.shape[0]
    X_bias = np.hstack((np.ones((k, 1)), X))
    Z = X_bias @ W.T
    P = softmax(Z)
    return np.argmax(P, axis=1)


def mypredict_proba_multiclass(W, X):
    """
    Вероятности принадлежности классам (для визуализации уверенности).
    Input:
        W — матрица весов (K, n+1)
        X — матрица признаков (k, n)
    Output:
        матрица вероятностей (k, K)
    """
    k = X.shape[0]
    X_bias = np.hstack((np.ones((k, 1)), X))
    Z = X_bias @ W.T
    return softmax(Z)
