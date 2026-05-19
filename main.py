from matplotlib import pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from core import Perceptron

# Генерация данных

X, y = make_classification(
    n_samples=500, # всего будет 500 объектов
    n_features=2, # у каждой точки 2 признака
    n_informative=2, # оба признака полезные
    n_redundant=0, # нет лишних признаков
    random_state=42, # фиксируем случайность
    n_clusters_per_class=1 # у каждого класса по одному облаку точек
)

# Разделяем на тренировочную и тестовые выборки

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

# Стандартизуем данные

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std


model = Perceptron(n_features=2)  # моделька которую будем обучать

# все обучение в этой функции
model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batchsize=32)

# визуализация
plt.plot(model.train_losses, label="train")
plt.plot(model.val_losses, label="val")

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.show()
