import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Perceptron:
    def __init__(
        self,
        n_features: int,
        init_type: str = "small_random",
        seed: int | None = None,
        loss_type: str = "bce",
        l2_lambda: float = 0,
        momentum_beta: float | None = None,
    ):
        """
        :param n_features: Число признаков
        :param init_type: тип инициализации весов
        :param seed: фиксируем случайность
        :param loss_type: функция потерь
        :param l2_lambda: коэффициент L2 регуляризации
        :param momentum_beta: коэффициент momentum
        """
        self.rng = np.random.default_rng(seed)
        self.loss_type = loss_type
        self.l2_lambda = l2_lambda
        self.momentum_beta = momentum_beta

        if init_type == "zeros":
            self.w = np.zeros(n_features)
        elif init_type == "large_random":
            self.w = self.rng.normal(0, 10, n_features)
        else:
            self.w = self.rng.normal(0, 0.01, n_features)

        self.b = 0
        self.v_w = np.zeros(n_features)
        self.v_b = 0

        # лоссы по эпохам
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.weight_norms = []

    def decision_function(self, X):
        """
        считаем линейную часть модели

        :param X: входные признаки
        :return: значения w @ x + b
        """
        X = np.asarray(X, dtype=float)

        return X @ self.w + self.b

    def forward(self, X):
        """
        прямой проход модели
        считаем z = X @ w + b
        потом пропускаем через sigmoid

        :param X: входные признаки
        :return: вероятности класса 1
        """
        z = self.decision_function(X)
        return sigmoid(z)

    def compute_loss(self, y_true, y_pred):
        """
        функция потерь
        бинарная кросс энтропия или hinge loss

        :param y_true: правильные ответы
        :param y_pred: предсказанные вероятности
        :return: значение функции потерь
        """
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()

        if self.loss_type == "hinge":
            y_signed = y_true * 2 - 1
            loss = np.mean(np.maximum(0, 1 - y_signed * y_pred))
        else:
            eps = 1e-15
            y_pred = np.clip(y_pred, eps, 1 - eps)

            loss = -np.mean(
                y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
            )

        if self.l2_lambda > 0:
            loss += self.l2_lambda * np.sum(self.w**2) / 2

        return loss

    def gradient_step(self, X_batch, y_batch, y_pred, lr):
        """
        один шаг градиентного спуска

        :param X_batch: батч входных признаков
        :param y_batch: правильные ответы для батча
        :param y_pred: предсказанные вероятности для батча
        :param lr: learning rate
        :return:
        """
        X_batch = np.asarray(X_batch, dtype=float)
        y_batch = np.asarray(y_batch, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()

        # реальный размер батча
        # нужен потому что последний батч может быть меньше batch_size
        m = len(y_batch)

        if self.loss_type == "hinge":
            y_signed = y_batch * 2 - 1
            margin = y_signed * y_pred
            active = margin < 1

            # для hinge loss градиент есть только у объектов внутри отступа
            dw = -(X_batch[active].T @ y_signed[active]) / m
            db = -np.sum(y_signed[active]) / m
        else:
            # ошибка модели
            # для sigmoid + binary cross entropy градиент по z равен y_pred - y_batch
            error = y_pred - y_batch

            # считаем dL/dw
            # X_batch.T имеет форму (n_features, batch_size)
            # error имеет форму (batch_size,)
            # результат имеет форму (n_features,)
            dw = X_batch.T @ error / m

            # считаем dL/db
            # bias один, поэтому берём среднюю ошибку по батчу
            db = np.mean(error)

        if self.l2_lambda > 0:
            dw += self.l2_lambda * self.w

        if self.momentum_beta is not None:
            self.v_w = self.momentum_beta * self.v_w + lr * dw
            self.v_b = self.momentum_beta * self.v_b + lr * db

            self.w -= self.v_w
            self.b -= self.v_b
            return

        # обновляем веса против направления роста loss
        self.w -= lr * dw
        self.b -= lr * db

    def fit(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs,
        lr,
        batchsize=None,
        batch_size=None,
        verbose=False,
        log_every=10,
    ):
        """

        :param X_train: тренировочные входные примеры
        :param y_train: тренировочные правильные ответы
        :param X_val: валидационные входные примеры
        :param y_val: валидационные правильные ответы
        :param epochs: количество эпох
        :param lr: learning rate
        :param batchsize: размер батча
        :param batch_size: размер батча
        :param verbose: печатать лог обучения
        :param log_every: как часто печатать лог
        :return:
        """
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float).ravel()
        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val, dtype=float).ravel()

        if batch_size is not None:
            batchsize = batch_size
        if batchsize is None:
            batchsize = 32

        # очищаем историю лоссов перед новым обучением
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.weight_norms = []

        for epoch in range(epochs):
            # перемешиваем данные перед каждой эпохой
            indices = self.rng.permutation(len(X_train))
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]

            for start_batch_index in range(0, len(X_train_shuffled), batchsize):
                X_batch = X_train_shuffled[
                    start_batch_index : start_batch_index + batchsize
                ]
                y_batch = y_train_shuffled[
                    start_batch_index : start_batch_index + batchsize
                ]

                if self.loss_type == "hinge":
                    y_pred = self.decision_function(X_batch)
                else:
                    y_pred = self.forward(X_batch)

                self.gradient_step(X_batch, y_batch, y_pred, lr)

            # считаем loss после полной эпохи на train
            if self.loss_type == "hinge":
                train_pred = self.decision_function(X_train)
                val_pred = self.decision_function(X_val)
            else:
                train_pred = self.forward(X_train)
                val_pred = self.forward(X_val)

            train_loss = self.compute_loss(y_train, train_pred)

            # считаем loss после полной эпохи на validation
            val_loss = self.compute_loss(y_val, val_pred)
            train_accuracy = accuracy_score(y_train, self.predict(X_train))
            val_accuracy = accuracy_score(y_val, self.predict(X_val))

            # сохраняем лоссы по эпохам
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_accuracy)
            self.val_accuracies.append(val_accuracy)
            self.weight_norms.append(float(np.linalg.norm(self.w)))

            if verbose and ((epoch + 1) % log_every == 0 or epoch == 0):
                print(
                    f"epoch={epoch + 1} "
                    f"train_loss={train_loss:.4f} "
                    f"val_loss={val_loss:.4f} "
                    f"train_acc={train_accuracy:.4f} "
                    f"val_acc={val_accuracy:.4f}"
                )

    def predict(self, X):
        """
        преобразовываем вероятность в класс

        :param X:
        :return:
        """
        if self.loss_type == "hinge":
            scores = self.decision_function(X)
            return (scores >= 0).astype(int)

        probs = self.forward(X)
        return (probs >= 0.5).astype(int)


def accuracy_score(y_true, y_pred):
    """
    считаем accuracy

    :param y_true: правильные ответы
    :param y_pred: предсказанные классы
    :return: доля правильных ответов
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    return float(np.mean(y_true == y_pred))


def precision_score(y_true, y_pred):
    """
    считаем precision

    :param y_true: правильные ответы
    :param y_pred: предсказанные классы
    :return: precision
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))

    if tp + fp == 0:
        return 0.0

    return float(tp / (tp + fp))


def recall_score(y_true, y_pred):
    """
    считаем recall

    :param y_true: правильные ответы
    :param y_pred: предсказанные классы
    :return: recall
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    if tp + fn == 0:
        return 0.0

    return float(tp / (tp + fn))


def f1_score(y_true, y_pred):
    """
    считаем f1-score

    :param y_true: правильные ответы
    :param y_pred: предсказанные классы
    :return: f1-score
    """
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    if precision + recall == 0:
        return 0.0

    return float(2 * precision * recall / (precision + recall))


def roc_curve_points(y_true, y_score):
    """
    считаем точки ROC кривой

    :param y_true: правильные ответы
    :param y_score: вероятности класса 1
    :return: false positive rate и true positive rate
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()

    thresholds = np.r_[np.inf, np.sort(np.unique(y_score))[::-1], -np.inf]
    fpr = []
    tpr = []

    positives = np.sum(y_true == 1)
    negatives = np.sum(y_true == 0)

    for threshold in thresholds:
        y_pred = (y_score >= threshold).astype(int)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))

        tpr.append(tp / positives if positives else 0)
        fpr.append(fp / negatives if negatives else 0)

    return np.asarray(fpr), np.asarray(tpr)


def roc_auc_score(y_true, y_score):
    """
    считаем ROC-AUC

    :param y_true: правильные ответы
    :param y_score: вероятности класса 1
    :return: площадь под ROC кривой
    """
    fpr, tpr = roc_curve_points(y_true, y_score)
    order = np.argsort(fpr)

    return float(np.trapezoid(tpr[order], fpr[order]))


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
