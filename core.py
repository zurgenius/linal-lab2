import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Perceptron:
    def __init__(self, n_features: int):
        """
        :param n_features: Число признаков
        """
        self.w = np.random.randn(n_features) * 0.01
        self.b = 0

        # лоссы по эпохам
        self.train_losses = []
        self.val_losses = []

    def forward(self, X):
        """
        прямой проход модели
        считаем z = X @ w + b
        потом пропускаем через sigmoid

        :param X: входные признаки
        :return: вероятности класса 1
        """
        X = np.asarray(X, dtype=float)

        z = X @ self.w + self.b
        return sigmoid(z)

    def compute_loss(self, y_true, y_pred):
        """
        функция потерь
        бинарная кросс энтропия

        :param y_true: правильные ответы
        :param y_pred: предсказанные вероятности
        :return: значение функции потерь
        """
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()

        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)

        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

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
        batchsize,
    ):
        """

        :param X_train: тренировочные входные примеры
        :param y_train: тренировочные правильные ответы
        :param X_val: валидационные входные примеры
        :param y_val: валидационные правильные ответы
        :param epochs: количество эпох
        :param lr: learning rate
        :param batchsize: размер батча
        :return:
        """
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float).ravel()
        X_val = np.asarray(X_val, dtype=float)
        y_val = np.asarray(y_val, dtype=float).ravel()

        # очищаем историю лоссов перед новым обучением
        self.train_losses = []
        self.val_losses = []

        for epoch in range(epochs):
            # перемешиваем данные перед каждой эпохой
            indices = np.random.permutation(len(X_train))
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]

            for start_batch_index in range(0, len(X_train_shuffled), batchsize):
                X_batch = X_train_shuffled[
                    start_batch_index : start_batch_index + batchsize
                ]
                y_batch = y_train_shuffled[
                    start_batch_index : start_batch_index + batchsize
                ]

                y_pred = self.forward(X_batch)

                self.gradient_step(X_batch, y_batch, y_pred, lr)

            # считаем loss после полной эпохи на train
            train_pred = self.forward(X_train)
            train_loss = self.compute_loss(y_train, train_pred)

            # считаем loss после полной эпохи на validation
            val_pred = self.forward(X_val)
            val_loss = self.compute_loss(y_val, val_pred)

            # сохраняем лоссы по эпохам
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

    def predict(self, X):
        """
        преобразовываем вероятность в класс

        :param X:
        :return:
        """
        probs = self.forward(X)
        return (probs >= 0.5).astype(int)
