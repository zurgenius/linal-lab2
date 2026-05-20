import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from core import Perceptron
from generation import generate_circle_data, generate_linear_data, generate_xor_data
from metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from plots import plot_decision_boundary


SEED = 42
EPOCHS = 100
BASE_LR = 0.1
BASE_BATCH_SIZE = 32

PARAMETER_EXPERIMENTS = [
    ("lr", [0.001, 0.01, 0.5, 1.0], "learning_rate.csv", "Learning rate", "lr_loss.png", "lr"),
    ("batch_size", [1, 16, 64, 256], "batch_size.csv", "Batch size", "batch_loss.png", "batch"),
    (
        "init_type",
        ["zeros", "small_random", "large_random"],
        "initialization.csv",
        "Initialization",
        "initialization_loss.png",
        "",
    ),
    (
        "loss_type",
        ["bce", "hinge"],
        "loss_functions.csv",
        "Loss functions",
        "loss_functions.png",
        "",
    ),
    ("l2_lambda", [0, 0.001, 0.01, 0.1], "l2_regularization.csv", "L2", "l2_loss.png", "lambda"),
    (
        "momentum_beta",
        [None, 0.5, 0.9, 0.99],
        "momentum.csv",
        "Momentum",
        "momentum_loss.png",
        "beta",
    ),
]

ARTIFACTS_DIR = Path("artifacts")
PLOTS_DIR = ARTIFACTS_DIR / "plots"
TABLES_DIR = ARTIFACTS_DIR / "tables"


def make_artifacts_dirs():
    """
    создаем папки для результатов

    :return:
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def make_base_dataset():
    """
    генерируем базовый датасет из задания

    :return: признаки и метки
    """
    # Генерация данных
    return make_classification(
        n_samples=500,  # всего будет 500 объектов
        n_features=2,  # у каждой точки 2 признака
        n_informative=2,  # оба признака полезные
        n_redundant=0,  # нет лишних признаков
        random_state=SEED,  # фиксируем случайность
        n_clusters_per_class=1,  # у каждого класса по одному облаку точек
    )


def prepare_base_data():
    """
    готовим базовый датасет из задания

    :return: train и test выборки
    """
    X, y = make_base_dataset()

    return prepare_train_test_data(X, y)


def prepare_train_test_data(X, y):
    """
    делим данные на train и test
    потом стандартизуем по train выборке

    :param X: признаки
    :param y: правильные ответы
    :return: train и test выборки
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        stratify=y,
        random_state=SEED,
    )

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, X_test, y_train, y_test


def train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    lr=BASE_LR,
    batch_size=BASE_BATCH_SIZE,
    init_type="small_random",
    loss_type="bce",
    l2_lambda=0,
    momentum_beta=None,
    verbose=False,
):
    """
    обучаем одну модель с заданными параметрами

    :param X_train: тренировочные входные примеры
    :param y_train: тренировочные правильные ответы
    :param X_test: тестовые входные примеры
    :param y_test: тестовые правильные ответы
    :param lr: learning rate
    :param batch_size: размер батча
    :param init_type: тип инициализации весов
    :param loss_type: функция потерь
    :param l2_lambda: коэффициент L2 регуляризации
    :param momentum_beta: коэффициент momentum
    :param verbose: печатать лог обучения
    :return: обученная модель
    """
    model = Perceptron(
        n_features=2,
        init_type=init_type,
        seed=SEED,
        loss_type=loss_type,
        l2_lambda=l2_lambda,
        momentum_beta=momentum_beta,
    )

    model.fit(
        X_train,
        y_train,
        X_test,
        y_test,
        epochs=EPOCHS,
        lr=lr,
        batchsize=batch_size,
        verbose=verbose,
        log_every=10,
    )

    return model


def collect_metrics(model, X_train, y_train, X_test, y_test):
    """
    считаем метрики для обученной модели

    :param model: обученный перцептрон
    :param X_train: тренировочные входные примеры
    :param y_train: тренировочные правильные ответы
    :param X_test: тестовые входные примеры
    :param y_test: тестовые правильные ответы
    :return: словарь с метриками
    """
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    test_score = model.forward(X_test)

    return {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred),
        "recall": recall_score(y_test, test_pred),
        "f1": f1_score(y_test, test_pred),
        "roc_auc": roc_auc_score(y_test, test_score),
        "final_train_loss": model.train_losses[-1],
        "final_test_loss": model.val_losses[-1],
        "weight_norm": float(np.linalg.norm(model.w)),
    }


def save_table(name, rows):
    """
    сохраняем таблицу в csv

    :param name: имя файла
    :param rows: строки таблицы
    :return: путь к файлу
    """
    path = TABLES_DIR / name

    if not rows:
        return path

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return path


def run_parameter_experiment(X_train, y_train, X_test, y_test, parameter, values):
    """
    запускаем эксперимент по одному параметру

    :param X_train: тренировочные входные примеры
    :param y_train: тренировочные правильные ответы
    :param X_test: тестовые входные примеры
    :param y_test: тестовые правильные ответы
    :param parameter: имя параметра
    :param values: значения параметра
    :return: модели и строки таблицы
    """
    models = []
    rows = []

    for value in values:
        kwargs = {parameter: value}
        model = train_model(X_train, y_train, X_test, y_test, **kwargs)
        metrics = collect_metrics(model, X_train, y_train, X_test, y_test)

        rows.append({"parameter": parameter, "value": value, **metrics})
        models.append(model)

    return models, rows


def run_dataset_experiments():
    """
    запускаем эксперименты на собственных датасетах

    :return: строки таблицы
    """
    datasets = {
        "linear": generate_linear_data(n_samples=500, noise=0.02, seed=SEED),
        "xor": generate_xor_data(n_samples=500, noise=0.02, seed=SEED),
        "circle": generate_circle_data(n_samples=500, noise=0.02, seed=SEED),
    }

    rows = []

    for name, (X, y) in datasets.items():
        X_train, X_test, y_train, y_test = prepare_train_test_data(X, y)
        model = train_model(X_train, y_train, X_test, y_test)
        metrics = collect_metrics(model, X_train, y_train, X_test, y_test)

        rows.append({"dataset": name, **metrics})
        plot_decision_boundary(model, X_test, y_test, f"dataset_{name}_boundary.png")

    return rows


def make_stratified_folds(y, n_splits=5, seed=SEED):
    """
    делаем стратифицированные фолды

    :param y: правильные ответы
    :param n_splits: число фолдов
    :param seed: фиксируем случайность
    :return: индексы фолдов
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    folds = [[] for _ in range(n_splits)]

    for class_value in np.unique(y):
        indices = np.where(y == class_value)[0]
        rng.shuffle(indices)

        for fold_index, part in enumerate(np.array_split(indices, n_splits)):
            folds[fold_index].extend(part.tolist())

    return [np.asarray(fold, dtype=int) for fold in folds]


def run_cross_validation(X, y, lr_values, batch_sizes):
    """
    запускаем 5-fold кросс-валидацию

    :param X: признаки
    :param y: правильные ответы
    :param lr_values: значения learning rate
    :param batch_sizes: размеры батча
    :return: строки таблицы и лучшие параметры
    """
    folds = make_stratified_folds(y, n_splits=5)
    rows = []

    for lr in lr_values:
        for batch_size in batch_sizes:
            scores = []

            for fold_index in range(5):
                test_indices = folds[fold_index]
                train_indices = np.hstack(
                    [folds[i] for i in range(5) if i != fold_index]
                )

                X_train = X[train_indices]
                X_test = X[test_indices]
                y_train = y[train_indices]
                y_test = y[test_indices]

                mean = X_train.mean(axis=0)
                std = X_train.std(axis=0)
                std[std == 0] = 1
                X_train = (X_train - mean) / std
                X_test = (X_test - mean) / std

                model = train_model(
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    lr=lr,
                    batch_size=batch_size,
                )
                scores.append(accuracy_score(y_test, model.predict(X_test)))

            rows.append(
                {
                    "lr": lr,
                    "batch_size": batch_size,
                    "mean_accuracy": float(np.mean(scores)),
                    "std_accuracy": float(np.std(scores)),
                }
            )

    best = max(rows, key=lambda row: row["mean_accuracy"])

    return rows, best
