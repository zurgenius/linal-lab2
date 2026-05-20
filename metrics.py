import numpy as np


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
