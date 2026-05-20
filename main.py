from experiments import (
    PARAMETER_EXPERIMENTS,
    collect_metrics,
    make_artifacts_dirs,
    make_base_dataset,
    prepare_base_data,
    run_cross_validation,
    run_dataset_experiments,
    run_parameter_experiment,
    save_table,
    train_model,
)
from plots import plot_base_loss, plot_decision_boundary, plot_losses, plot_roc


def main():
    """
    запускаем все эксперименты из задания

    :return:
    """
    make_artifacts_dirs()

    X_train, X_test, y_train, y_test = prepare_base_data()

    base_model = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        verbose=True,
    )
    base_metrics = collect_metrics(base_model, X_train, y_train, X_test, y_test)

    plot_base_loss(base_model)
    plot_decision_boundary(base_model, X_test, y_test, "base_boundary.png")
    plot_decision_boundary(
        base_model, X_test, y_test, "classification_errors.png", wrong_only=True
    )
    plot_roc(base_model, X_test, y_test)
    save_table("base_metrics.csv", [base_metrics])

    for parameter, values, table_name, title, plot_name, label_prefix in PARAMETER_EXPERIMENTS:
        models, rows = run_parameter_experiment(
            X_train, y_train, X_test, y_test, parameter, values
        )
        save_table(table_name, rows)

        labels = [
            f"{label_prefix}={value}" if label_prefix else str(value)
            for value in values
        ]
        plot_losses(models, labels, title, plot_name)

    dataset_rows = run_dataset_experiments()
    save_table("datasets.csv", dataset_rows)

    # для cross-validation берем исходные не стандартизованные данные
    X, y = make_base_dataset()
    cv_rows, best_cv = run_cross_validation(
        X, y, lr_values=[0.001, 0.01, 0.1, 0.5], batch_sizes=[16, 32, 64]
    )
    save_table("cross_validation.csv", cv_rows)

    print(
        "Готово. "
        f"Лучшие параметры CV: lr={best_cv['lr']}, "
        f"batch_size={best_cv['batch_size']}"
    )


if __name__ == "__main__":
    main()
