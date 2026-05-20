import numpy as np

from metrics import accuracy_score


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
