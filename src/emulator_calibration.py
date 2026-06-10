# src/emulator_calibration.py

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def save_normalization_stats(
    mu_x,
    std_x,
    mu_y,
    std_y,
    input_labels=("Q0", "a"),
    target_labels=("f_bound", "sigma_v", "r_h"),
    save_dir= "outputs/results"
):
    """
    Save train-set normalization statistics needed for inference.
    """
    os.makedirs(save_dir, exist_ok=True)

    np.savez(
        os.path.join(save_dir, "normalization_stats.npz"),
        mu_x=np.asarray(mu_x),
        std_x=np.asarray(std_x),
        mu_y=np.asarray(mu_y),
        std_y=np.asarray(std_y),
        input_labels=np.asarray(input_labels),
        target_labels=np.asarray(target_labels),
    )


def calibrate_on_validation(
    x_val,
    y_val,
    x_val_norm,
    y_val_norm,
    ensemble,
    mu_y,
    std_y,
    predict_ensemble,
    denormalize,
    estimate_aleatoric_from_validation,
    combine_uncertainties,
    labels=("f_bound", "sigma_v", "r_h"),
    save_dir="outputs/results",
):
    """
    Validation/calibration stage.

    Purpose:
      - evaluate NN ensemble on validation data
      - estimate aleatoric uncertainty from validation residuals
      - compute validation coverage
      - choose likelihood widths for inference
      - save all calibration artifacts
    """
    os.makedirs(save_dir, exist_ok=True)


    # 1. Validation prediction

    mean_val_norm, epistemic_val_std_norm, _ = predict_ensemble(
        ensemble,
        x_val_norm,
    )

    aleatoric_std_norm = estimate_aleatoric_from_validation(
        y_val_norm,
        mean_val_norm,
    )

    aleatoric_val_std_norm, total_val_std_norm = combine_uncertainties(
        epistemic_val_std_norm,
        aleatoric_std_norm,
    )
    np.save(
    os.path.join(save_dir, "aleatoric_std_norm.npy"),
    np.asarray(aleatoric_std_norm),
    )

    y_val_regular = np.asarray(denormalize(y_val_norm, mu_y, std_y))
    mean_val_regular = np.asarray(denormalize(mean_val_norm, mu_y, std_y))

    std_y_np = np.asarray(std_y)
    epistemic_val_std_regular = np.asarray(epistemic_val_std_norm) * std_y_np
    aleatoric_val_std_regular = np.asarray(aleatoric_val_std_norm) * std_y_np
    total_val_std_regular = np.asarray(total_val_std_norm) * std_y_np

    # 2. Validation accuracy
    
    accuracy_rows = []

    for i, label in enumerate(labels):
        y_i = y_val_regular[:, i]
        pred_i = mean_val_regular[:, i]

        accuracy_rows.append({
            "split": "validation",
            "model": "nn_ensemble",
            "target": label,
            "mae": float(mean_absolute_error(y_i, pred_i)),
            "rmse": float(np.sqrt(mean_squared_error(y_i, pred_i))),
            "r2": float(r2_score(y_i, pred_i)),
        })

    validation_accuracy_df = pd.DataFrame(accuracy_rows)
    validation_accuracy_df.to_csv(
        os.path.join(save_dir, "validation_accuracy_metrics.csv"),
        index=False,
    )

 
    # 3. Validation calibration
    residual = y_val_regular - mean_val_regular

    lower_95 = mean_val_regular - 1.96 * total_val_std_regular
    upper_95 = mean_val_regular + 1.96 * total_val_std_regular
    inside_95 = (y_val_regular >= lower_95) & (y_val_regular <= upper_95)

    lower_68 = mean_val_regular - total_val_std_regular
    upper_68 = mean_val_regular + total_val_std_regular
    inside_68 = (y_val_regular >= lower_68) & (y_val_regular <= upper_68)

    calibration_rows = []

    for i, label in enumerate(labels):
        sigma_i = total_val_std_regular[:, i]
        residual_i = residual[:, i]

        # Avoid division by zero in z-score diagnostics.
        safe_sigma_i = np.where(sigma_i > 0, sigma_i, np.nan)
        z_i = residual_i / safe_sigma_i

        calibration_rows.append({
            "split": "validation",
            "target": label,
            "coverage_68": float(np.nanmean(inside_68[:, i])),
            "target_coverage_68": 0.68,
            "coverage_95": float(np.nanmean(inside_95[:, i])),
            "target_coverage_95": 0.95,
            "avg_interval_width_95": float(np.nanmean(upper_95[:, i] - lower_95[:, i])),
            "mean_residual": float(np.nanmean(residual_i)),
            "std_residual": float(np.nanstd(residual_i)),
            "mean_predicted_total_std": float(np.nanmean(sigma_i)),
            "std_z_score": float(np.nanstd(z_i)),
        })

    validation_calibration_df = pd.DataFrame(calibration_rows)
    validation_calibration_df.to_csv(
        os.path.join(save_dir, "validation_calibration_metrics.csv"),
        index=False,
    )

   
    # 4. Choose likelihood widths for inference

    # Use validation RMSE as the likelihood width per target.

    likelihood_rows = []

    for i, label in enumerate(labels):
        rmse_i = np.sqrt(mean_squared_error(
            y_val_regular[:, i],
            mean_val_regular[:, i],
        ))

        mean_total_std_i = np.nanmean(total_val_std_regular[:, i])

        # Conservative: do not let likelihood width be smaller than
        # either validation RMSE or predicted uncertainty scale.
        sigma_like_i = max(float(rmse_i), float(mean_total_std_i))

        likelihood_rows.append({
            "target": label,
            "validation_rmse": float(rmse_i),
            "mean_total_std": float(mean_total_std_i),
            "likelihood_sigma": sigma_like_i,
            "source": "max(validation_rmse, mean_validation_total_std)",
        })

    likelihood_df = pd.DataFrame(likelihood_rows)
    likelihood_df.to_csv(
        os.path.join(save_dir, "validation_likelihood_widths.csv"),
        index=False,
    )

    with open(os.path.join(save_dir, "likelihood_widths.json"), "w") as f:
        json.dump(
            {
                row["target"]: row["likelihood_sigma"]
                for _, row in likelihood_df.iterrows()
            },
            f,
            indent=2,
        )

    # 5. Save validation predictions
  
    pred_df = pd.DataFrame({
        "Q0": x_val[:, 0],
        "a": x_val[:, 1],
    })

    for i, label in enumerate(labels):
        pred_df[f"{label}_true"] = y_val_regular[:, i]
        pred_df[f"{label}_pred"] = mean_val_regular[:, i]
        pred_df[f"{label}_residual"] = residual[:, i]
        pred_df[f"{label}_epistemic_std"] = epistemic_val_std_regular[:, i]
        pred_df[f"{label}_aleatoric_std"] = aleatoric_val_std_regular[:, i]
        pred_df[f"{label}_total_std"] = total_val_std_regular[:, i]
        pred_df[f"{label}_lower_95"] = lower_95[:, i]
        pred_df[f"{label}_upper_95"] = upper_95[:, i]
        pred_df[f"{label}_inside_95"] = inside_95[:, i]

    pred_df.to_csv(
        os.path.join(save_dir, "validation_predictions.csv"),
        index=False,
    )

    print("\n=== Validation accuracy ===")
    print(validation_accuracy_df)

    print("\n=== Validation calibration ===")
    print(validation_calibration_df)

    print("\n=== Likelihood widths for inference ===")
    print(likelihood_df)

    return {
        "validation_accuracy": validation_accuracy_df,
        "validation_calibration": validation_calibration_df,
        "likelihood_widths": likelihood_df,
        "validation_predictions": pred_df,
        "aleatoric_std_norm": aleatoric_std_norm,
    }