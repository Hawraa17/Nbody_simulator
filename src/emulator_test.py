# src/emulator_test_report.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# from sklearn.linear_model import LinearRegression
# from sklearn.neighbors import KNeighborsRegressor


def final_test_report(
    x_train,
    y_train,
    x_test,
    y_test,
    x_test_norm,
    y_test_norm,
    ensemble,
    mu_y,
    std_y,
    predict_ensemble,
    denormalize,
    combine_uncertainties,
    aleatoric_std_norm,
    likelihood_widths_df,
    labels=("f_bound", "sigma_v", "r_h"),
    save_dir="outputs/results",
):
    """
    Final held-out test report.

    Purpose:
      - evaluate final model on test set
      - make predicted-vs-true report plots
      - report calibration using validation-derived likelihood widths

    This function does NOT choose or tune likelihood widths.
    """
    os.makedirs(save_dir, exist_ok=True)

  
    # 1. NN ensemble prediction on test
    mean_test_norm, epistemic_test_std_norm, preds_test_norm = predict_ensemble(
        ensemble,
        x_test_norm,
    )

    aleatoric_test_std_norm, total_test_std_norm = combine_uncertainties(
        epistemic_test_std_norm,
        aleatoric_std_norm,
    )

    y_test_regular = np.asarray(denormalize(y_test_norm, mu_y, std_y))
    mean_test_regular = np.asarray(denormalize(mean_test_norm, mu_y, std_y))

    preds_test_regular = np.asarray(denormalize(preds_test_norm, mu_y, std_y))

    model_predictions = {
        "nn_ensemble_mean": mean_test_regular,
    }

    for i, pred in enumerate(preds_test_regular):
        model_predictions[f"nn_member_{i}"] = pred

    std_y_np = np.asarray(std_y)
    epistemic_test_std_regular = np.asarray(epistemic_test_std_norm) * std_y_np
    aleatoric_test_std_regular = np.asarray(aleatoric_test_std_norm) * std_y_np
    total_test_std_regular = np.asarray(total_test_std_norm) * std_y_np

    # 2. Test accuracy metrics
  
    accuracy_rows = []

    for model_name, pred in model_predictions.items():
        pred = np.asarray(pred)

        for i, label in enumerate(labels):
            y_i = y_test_regular[:, i]
            pred_i = pred[:, i]

            accuracy_rows.append({
                "split": "test",
                "model": model_name,
                "target": label,
                "mae": float(mean_absolute_error(y_i, pred_i)),
                "rmse": float(np.sqrt(mean_squared_error(y_i, pred_i))),
                "r2": float(r2_score(y_i, pred_i)),
            })

    test_accuracy_df = pd.DataFrame(accuracy_rows)
    test_accuracy_df.to_csv(
        os.path.join(save_dir, "test_accuracy_metrics.csv"),
        index=False,
    )

    # 4. Test uncertainty summary
    uncertainty_rows = []

    for i, label in enumerate(labels):
        mean_epistemic_var = np.mean(epistemic_test_std_regular[:, i] ** 2)
        mean_aleatoric_var = np.mean(aleatoric_test_std_regular[:, i] ** 2)
        mean_total_var = np.mean(total_test_std_regular[:, i] ** 2)

        uncertainty_rows.append({
            "split": "test",
            "target": label,
            "mean_epistemic_std": float(np.mean(epistemic_test_std_regular[:, i])),
            "mean_aleatoric_std": float(np.mean(aleatoric_test_std_regular[:, i])),
            "mean_total_std": float(np.mean(total_test_std_regular[:, i])),
            "epistemic_variance_fraction": float(mean_epistemic_var / mean_total_var),
            "aleatoric_variance_fraction": float(mean_aleatoric_var / mean_total_var),
        })

    test_uncertainty_df = pd.DataFrame(uncertainty_rows)
    test_uncertainty_df.to_csv(
        os.path.join(save_dir, "test_uncertainty_summary.csv"),
        index=False,
    )

    # 5. Test calibration using frozen validation likelihood widths
    likelihood_sigma = np.array([
        float(
            likelihood_widths_df
            .loc[likelihood_widths_df["target"] == label, "likelihood_sigma"]
            .iloc[0]
        )
        for label in labels
    ])

    lower_95_like = mean_test_regular - 1.96 * likelihood_sigma.reshape(1, -1)
    upper_95_like = mean_test_regular + 1.96 * likelihood_sigma.reshape(1, -1)
    inside_95_like = (
        (y_test_regular >= lower_95_like)
        & (y_test_regular <= upper_95_like)
    )

    calibration_rows = []

    for i, label in enumerate(labels):
        calibration_rows.append({
            "split": "test",
            "target": label,
            "coverage_95_using_validation_likelihood_width": float(
                np.mean(inside_95_like[:, i])
            ),
            "target_coverage_95": 0.95,
            "validation_likelihood_sigma": float(likelihood_sigma[i]),
            "avg_interval_width_95": float(
                np.mean(upper_95_like[:, i] - lower_95_like[:, i])
            ),
        })

    test_calibration_df = pd.DataFrame(calibration_rows)
    test_calibration_df.to_csv(
        os.path.join(save_dir, "test_calibration_using_validation_widths.csv"),
        index=False,
    )

    joint_coverage = float(np.mean(np.all(inside_95_like, axis=1)))

    with open(os.path.join(save_dir, "test_joint_coverage_using_validation_widths.txt"), "w") as f:
        f.write(f"joint_coverage_95 = {joint_coverage:.6f}\n")

    # 6. Save test predictions table
    pred_df = pd.DataFrame({
        "Q0": x_test[:, 0],
        "a": x_test[:, 1],
    })

    for i, label in enumerate(labels):
        pred_df[f"{label}_true"] = y_test_regular[:, i]
        pred_df[f"{label}_pred"] = mean_test_regular[:, i]
        pred_df[f"{label}_residual"] = y_test_regular[:, i] - mean_test_regular[:, i]
        pred_df[f"{label}_epistemic_std"] = epistemic_test_std_regular[:, i]
        pred_df[f"{label}_aleatoric_std"] = aleatoric_test_std_regular[:, i]
        pred_df[f"{label}_total_std"] = total_test_std_regular[:, i]
        pred_df[f"{label}_likelihood_sigma_from_validation"] = likelihood_sigma[i]
        pred_df[f"{label}_lower_95_validation_width"] = lower_95_like[:, i]
        pred_df[f"{label}_upper_95_validation_width"] = upper_95_like[:, i]
        pred_df[f"{label}_inside_95_validation_width"] = inside_95_like[:, i]

    pred_df.to_csv(
        os.path.join(save_dir, "test_predictions.csv"),
        index=False,
    )
    fig, axs = plt.subplots(1,len(labels), figsize=(6* len(labels),6))
    # 7. Predicted-vs-true plots for report
    for i, label in enumerate(labels):
        ax = axs[i]
        y_i = y_test_regular[:, i]
        pred_i = mean_test_regular[:, i]
        err_i = 1.96 * likelihood_sigma[i]

        rmse = np.sqrt(mean_squared_error(y_i, pred_i))
        r2 = r2_score(y_i, pred_i)

        
        ax.errorbar(
            y_i,
            pred_i,
            yerr=err_i,
            fmt="o",
            alpha=0.65,
            capsize=2,
            label="NN ensemble",
        )

        min_val = min(y_i.min(), pred_i.min())
        max_val = max(y_i.max(), pred_i.max())

        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            "k--",
            label="perfect prediction",
        )

        ax.set_xlabel(f"True {label}")
        ax.set_ylabel(f"Predicted {label}")
        ax.set_title(
            f"{label}: held-out test prediction\n"
            f"RMSE={rmse:.3e}, R2={r2:.3f}"
        )
        ax.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join("outputs/figures", "test_prediction_accuracy_3panel.png"),
        dpi=200,
    )
    plt.close()
    print("\n=== Final test accuracy ===")
    print(test_accuracy_df)

    print("\n=== Final test uncertainty summary ===")
    print(test_uncertainty_df)

    print("\n=== Final test calibration using validation widths ===")
    print(test_calibration_df)

    print(f"\nFinal test joint 95% coverage: {joint_coverage:.3f}")

    return {
        "test_accuracy": test_accuracy_df,
        "test_uncertainty": test_uncertainty_df,
        "test_calibration": test_calibration_df,
        "test_predictions": pred_df,
        "joint_coverage": joint_coverage,
    }