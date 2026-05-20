import numpy as np


def add_label_noise(y, noise, seed=None):
    """
    добавляем шум в метки
    каждая метка меняется с вероятностью noise

    :param y: правильные ответы
    :param noise: вероятность сменить метку
    :param seed: фиксируем случайность
    :return: зашумленные метки
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int).copy()
    mask = rng.random(len(y)) < noise
    y[mask] = 1 - y[mask]

    return y


def generate_linear_data(n_samples=500, centers=None, cov=None, noise=0, seed=None):
    """
    генерируем линейно разделимые данные
    это два гауссовых облака точек

    :param n_samples: число объектов
    :param centers: центры двух облаков
    :param cov: ковариационная матрица
    :param noise: вероятность сменить метку
    :param seed: фиксируем случайность
    :return: признаки и метки
    """
    rng = np.random.default_rng(seed)

    if centers is None:
        centers = [(-2, -2), (2, 2)]
    if cov is None:
        cov = [[0.6, 0], [0, 0.6]]

    n_first = n_samples // 2
    n_second = n_samples - n_first

    X_first = rng.multivariate_normal(centers[0], cov, n_first)
    X_second = rng.multivariate_normal(centers[1], cov, n_second)

    X = np.vstack([X_first, X_second])
    y = np.r_[np.zeros(n_first, dtype=int), np.ones(n_second, dtype=int)]

    indices = rng.permutation(n_samples)
    X = X[indices]
    y = y[indices]

    return X, add_label_noise(y, noise, seed)


def generate_xor_data(n_samples=500, noise=0, seed=None):
    """
    генерируем данные xor
    классы лежат в разных углах квадрата

    :param n_samples: число объектов
    :param noise: вероятность сменить метку
    :param seed: фиксируем случайность
    :return: признаки и метки
    """
    rng = np.random.default_rng(seed)

    X = rng.uniform(-1, 1, (n_samples, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)

    return X, add_label_noise(y, noise, seed)


def generate_circle_data(n_samples=500, noise=0, seed=None):
    """
    генерируем данные окружность
    один класс внутри круга, второй снаружи

    :param n_samples: число объектов
    :param noise: вероятность сменить метку
    :param seed: фиксируем случайность
    :return: признаки и метки
    """
    rng = np.random.default_rng(seed)

    X = rng.uniform(-1.5, 1.5, (n_samples, 2))
    radius = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    y = (radius > 0.75).astype(int)

    return X, add_label_noise(y, noise, seed)
