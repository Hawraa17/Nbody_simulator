from src.emulator import get_normalization_stats, normalize, denormalize
from src.emulator import ClusterMLP, loss_fn, make_step

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optax
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
import os
# data Training 
def train_single_model(x_train, y_train, x_val, y_val, layer_sizes, key,
                    n_epochs=30000, learning_rate=1e-3, 
                    patience=20,
                    check_every=100,
                    min_delta=1e-5,):
    
    model = ClusterMLP(layer_sizes, key)
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    best_model = model
    best_val_loss = float("inf")
    train_losses= []
    val_losses = []
    bad_checks = 0
    
    for epoch in range(n_epochs):
        model, opt_state, train_loss = make_step(
            model, opt_state, x_train, y_train, optimizer
        )
        assert not jnp.any(jnp.isnan(train_loss))
        
        if epoch % check_every == 0:
            val_loss = float(loss_fn(model, x_val, y_val))

            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_model = model
                bad_checks = 0
            else : 
                bad_checks += 1
                
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            if bad_checks >= patience:
                print(f"Early stopping at epoch {epoch}. Best val loss={best_val_loss:.4e}")
                break

    plt.plot(train_losses, label="train_losses")
    plt.plot(val_losses, label="val_losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.legend(loc='best')
    plt.savefig('outputs/figures/train_val_loss.png')


    return best_model

def train_ensemble(x_train, y_train, x_val, y_val,
                   n_epochs, learning_rate,
                   num_members=5,
                   layer_sizes=[2, 64, 64, 3],
                   seed=42, save_dir="outputs/models"):
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, num_members)

    ensemble = []
    for i, k in enumerate(keys):
        model = train_single_model(
            x_train, y_train,
            x_val, y_val,
            layer_sizes,
            k, 
            n_epochs, learning_rate
        )
        eqx.tree_serialise_leaves(f"outputs/models/model_{i}.eqx", model)
        ensemble.append(model)
        
    return ensemble

def predict_ensemble(ensemble, x):
    preds = jnp.stack(
        [jax.vmap(model)(x) for model in ensemble],
        axis=0,
    )

    mean_pred = jnp.mean(preds, axis=0)

    # Epistemic uncertainty: model-to-model disagreement.
    epistemic_std = jnp.std(preds, axis=0, ddof=1)

    return mean_pred, epistemic_std, preds


def evaluate(y_true, y_pred, name):
    print(f"\n=== {name} ===")

    row = {"model": name}
    for i, label in enumerate(["f_bound", "sigma_v", "r_h"]):
        mse = mean_squared_error(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true[:, i], y_pred[:, i])


        print(f"{label:10s} | MSE={mse:.4e} | RMSE={rmse:.4e} | R2={r2:.3f}")
        row[f"{label}_MSE"] = float(mse)
        row[f"{label}_RMSE"] = float(rmse)
        row[f"{label}_R2"] = float(r2)
    save_path = "outputs/results/metrics.csv"
    if save_path is not None:
        df_row = pd.DataFrame([row])

        # append if file exists
        if os.path.exists(save_path):
            df_row.to_csv(save_path, mode="a", header=False, index=False)
        else:
            df_row.to_csv(save_path, index=False)

    return row

def estimate_aleatoric_from_validation(y_val, mean_val_pred):
    residuals = y_val - mean_val_pred

    # One aleatoric std per output: f_bound, sigma_v, r_h.
    aleatoric_std = jnp.std(residuals, axis=0, ddof=1)

    return aleatoric_std

def combine_uncertainties(epistemic_std, aleatoric_std):
    aleatoric_std = jnp.broadcast_to(
        aleatoric_std,
        epistemic_std.shape,
    )

    total_std = jnp.sqrt(epistemic_std**2 + aleatoric_std**2)

    return aleatoric_std, total_std
