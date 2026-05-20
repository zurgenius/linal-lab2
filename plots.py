from pathlib import Path

import matplotlib
import numpy as np

from metrics import roc_auc_score, roc_curve_points

matplotlib.use("Agg")

from matplotlib import pyplot as plt


PLOTS_DIR = Path("artifacts") / "plots"


def plot_losses(models, labels, title, filename):
    """
    строим графики loss

    :param models: модели
    :param labels: подписи
    :param title: заголовок
    :param filename: имя файла
    :return: путь к графику
    """
    plt.figure(figsize=(9, 6))

    for model, label in zip(models, labels, strict=True):
        plt.plot(model.val_losses, label=label)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)

    path = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

    return path


def plot_base_loss(model):
    """
    строим график train и test loss для базовой модели

    :param model: обученная модель
    :return: путь к графику
    """
    plt.figure(figsize=(9, 6))
    plt.plot(model.train_losses, label="train")
    plt.plot(model.val_losses, label="test")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Базовое обучение")
    plt.legend()
    plt.grid(alpha=0.3)

    path = PLOTS_DIR / "base_loss.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

    return path


def plot_decision_boundary(model, X, y, filename, wrong_only=False):
    """
    рисуем разделяющую прямую

    :param model: обученная модель
    :param X: признаки
    :param y: правильные ответы
    :param filename: имя файла
    :param wrong_only: подсветить только ошибки
    :return: путь к графику
    """
    plt.figure(figsize=(8, 6))

    y_pred = model.predict(X)
    wrong = y_pred != y

    plt.scatter(X[y == 0, 0], X[y == 0, 1], label="class 0", alpha=0.7)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], label="class 1", alpha=0.7)

    if wrong_only:
        plt.scatter(
            X[wrong, 0],
            X[wrong, 1],
            label="wrong",
            facecolors="none",
            edgecolors="red",
            s=110,
            linewidths=1.6,
        )

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xs = np.linspace(x_min, x_max, 200)
    ys = np.linspace(y_min, y_max, 200)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.c_[xx.ravel(), yy.ravel()]
    scores = model.decision_function(grid).reshape(xx.shape)

    if scores.min() <= 0 <= scores.max():
        plt.contour(xx, yy, scores, levels=[0], colors="black")
        plt.plot([], [], color="black", label="boundary")
    else:
        # если настоящая прямая не попала в кадр, показываем ее направление
        # параллельной линией через центр графика
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        proxy_b = -(model.w[0] * center_x + model.w[1] * center_y)

        if abs(model.w[1]) < 1e-12:
            plt.axvline(center_x, color="black", linestyle="--", label="boundary outside plot")
        else:
            ys = -(model.w[0] * xs + proxy_b) / model.w[1]
            plt.plot(xs, ys, color="black", linestyle="--", label="boundary outside plot")

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Разделяющая граница")
    plt.legend()
    plt.grid(alpha=0.3)

    path = PLOTS_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

    return path


def plot_roc(model, X_test, y_test):
    """
    строим ROC кривую

    :param model: обученная модель
    :param X_test: тестовые входные примеры
    :param y_test: тестовые правильные ответы
    :return: путь к графику
    """
    y_score = model.forward(X_test)
    fpr, tpr = roc_curve_points(y_test, y_score)
    auc = roc_auc_score(y_test, y_score)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC кривая")
    plt.legend()
    plt.grid(alpha=0.3)

    path = PLOTS_DIR / "roc_curve.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

    return path
