"""COMP 536 Final Project"""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(
        description="COMP 536 Final Project : surrogate"
    )
    parser.add_argument(
        "command",
        choices=["test", "cluster_energy", "make_data", "train_emulator","emulator_test", "run_inference","make-figures"],
        help="test | cluster_energy | make_data | train_emulator| emulator_test | run_inference | make-figures",
    )
    args = parser.parse_args()

    Path("outputs/models").mkdir(parents=True, exist_ok=True)
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    Path("outputs/results").mkdir(parents=True, exist_ok=True)

    if args.command == "test":
        sys.exit(subprocess.call(["pytest", "-v"]))
    if args.command == "cluster_energy":
        import jax.numpy as jnp
        from src.diagnostics import energy_validation
        from src.simulation import make_param, plummer_ic
        
        # check cluster energy diagnostics 
        df = make_param(1)
        n_steps = 10000 # number of steps 
        dt = 1e-3 # time step
        a= df["a"].values[0]
        Q0 = df["Q0"].values[0]
        G= 1
        eps = 0.005 * a
        eps2 = eps**2
        initial_state = plummer_ic( a, Q0, 100, 42,G)
        energy_validation(initial_state, n_steps, dt, G, eps2)
    
    if args.command == "make_data":
        from src.simulation import make_param
        from scripts.generate_data import tiny_debug_set, simulation_driver
        n_stars= 200
        N_param = 100 # number of simulations
        param = make_param(N_param)
        df = simulation_driver(
            param,
            N=n_stars,
            dt=0.001,
            n_steps=10000,
            out_csv="data/emulator_dataset.csv",
            G = 1, 
            eps_frac = 0.01 
        )
        
    if args.command == "make-figures":  
        from src.summary_stats import data_validation
        import pandas as pd
        df = pd.read_csv("data/emulator_dataset.csv")
        data_validation(df) 
        
    if args.command == "train_emulator": 
        import pandas as pd
        import numpy as np
        from src.emulator import get_normalization_stats, normalize, denormalize
        from scripts.train_emulator import train_ensemble, predict_ensemble, evaluate
        from scripts.train_emulator import estimate_aleatoric_from_validation, combine_uncertainties       
        from src.emulator_calibration import save_normalization_stats, calibrate_on_validation
        from sklearn.linear_model import LinearRegression
        from sklearn.neighbors import KNeighborsRegressor
        df = pd.read_csv("data/emulator_dataset.csv")
        train = df[df["split"] == "train"]
        val = df[df["split"] == "validation"]

        # prep data 
        x_train = train[["Q0", "a"]].values
        y_train = train[["f_bound", "sigma_v_km_s", "r_h_pc"]].values

        x_val = val[["Q0", "a"]].values
        y_val = val[["f_bound","sigma_v_km_s", "r_h_pc"]].values
        
        mu_x, std_x = get_normalization_stats(x_train)
        mu_y, std_y = get_normalization_stats(y_train)

        x_train_norm = normalize(x_train, mu_x, std_x)
        x_val_norm   = normalize(x_val,   mu_x, std_x)
     
        y_train_norm = normalize(y_train, mu_y, std_y)
        y_val_norm   = normalize(y_val,   mu_y, std_y)
        
        # print(np.mean(x_train_norm), np.std(x_train_norm))
        # print(np.mean(x_val_norm), np.std(x_val_norm))
        
        # print(np.mean(y_train_norm), np.std(y_train_norm))
        # print(np.mean(y_val_norm), np.std(y_val_norm))
        
        # initialize training layers
        LAYERS = [2,64,64,3]
        n_epochs = 30000
        learning_rate = 1e-3
        # Mean baseline
        mean_baseline_pred = np.tile(y_train.mean(axis=0), (len(y_val), 1))

        # Linear regression baseline
        linear = LinearRegression()
        linear.fit(x_train, y_train)
        linear_pred = linear.predict(x_val)

        # kNN baseline
        knn = KNeighborsRegressor(n_neighbors=5, weights="distance")
        knn.fit(x_train, y_train)
        knn_pred = knn.predict(x_val)

        # evaluate on validation
        evaluate(y_val, mean_baseline_pred, "Training mean baseline")
        evaluate(y_val, linear_pred, "linear Reg (val)")
        evaluate(y_val, knn_pred, "kNN (val)")

        # evaluate ensemble 
        ensemble = train_ensemble(x_train_norm, y_train_norm, x_val_norm, y_val_norm,
                   n_epochs, learning_rate,
                   num_members=1,
                   layer_sizes=LAYERS,
                   seed=42,
                   )
        mean_pred, _ , _= predict_ensemble(ensemble, x_val_norm)
        mean_pred = denormalize(mean_pred, mu_y, std_y)

        evaluate(y_val, mean_pred, "NN ensemble (val)")

        df_pred = pd.DataFrame({
            "Q0": x_val[:, 0],
            "a": x_val[:, 1],
            "f_bound_true": y_val[:, 0],
            "f_bound_pred": mean_pred[:, 0],
            "sigma_v_true": y_val[:, 1],
            "sigma_v_pred": mean_pred[:, 1],
            "r_h_true": y_val[:, 2],
            "r_h_pred": mean_pred[:, 2],
        })
        df_pred.to_csv("outputs/results/nn_predictions_val.csv", index=False)
    
        save_normalization_stats(
            mu_x,
            std_x,
            mu_y,
            std_y,
            input_labels=("Q0", "a"),
            target_labels=("f_bound", "sigma_v", "r_h"),
            save_dir= "outputs/results"
        )
        # evaluate ensemble 
        ensemble5 = train_ensemble(x_train_norm, y_train_norm, x_val_norm, y_val_norm,
                    n_epochs= 30000, learning_rate = 1e-3,
                    num_members=5,
                    layer_sizes=[2,64,64,3],
                    seed=42, 
                    )
        calibrate_on_validation(
        x_val= x_val,
        y_val= y_val,
        x_val_norm = x_val_norm ,
        y_val_norm =  y_val_norm,
        ensemble = ensemble5,
        mu_y = mu_y,
        std_y = std_y,
        predict_ensemble = predict_ensemble,
        denormalize = denormalize,
        estimate_aleatoric_from_validation = estimate_aleatoric_from_validation,
        combine_uncertainties = combine_uncertainties ,
        labels=("f_bound", "sigma_v", "r_h"),
        save_dir="outputs/results",
        )
    if args.command == "emulator_test": 
        import pandas as pd
        import os
        import numpy as np
        import jax
        import equinox as eqx
        from src.emulator import ClusterMLP, normalize, denormalize
        from scripts.train_emulator import predict_ensemble, combine_uncertainties       
        from src.emulator_test import final_test_report
        df = pd.read_csv("data/emulator_dataset.csv")
        train = df[df["split"] == "train"]
        test = df[df["split"] == "test"]
        
        # prep data 
        x_train = train[["Q0", "a"]].values
        y_train = train[["f_bound", "sigma_v_km_s", "r_h_pc"]].values
        
        x_test = test[["Q0", "a"]].values
        y_test = test[["f_bound", "sigma_v_km_s", "r_h_pc"]].values
        
        save_dir = "outputs/results"

        stats = np.load(os.path.join(save_dir, "normalization_stats.npz"))

        mu_x = stats["mu_x"]
        std_x = stats["std_x"]
        mu_y = stats["mu_y"]
        std_y = stats["std_y"]

        x_test_norm = (x_test - mu_x) / std_x
        y_test_norm = (y_test - mu_y) / std_y
        
        aleatoric_std_norm = np.load(
            os.path.join(save_dir, "aleatoric_std_norm.npy")
        )

        likelihood_widths_df = pd.read_csv(
            os.path.join(save_dir, "validation_likelihood_widths.csv")
        )

        def load_ensemble(
            model_dir="outputs/models",
            num_members=5,
            layer_sizes=[2, 64, 64, 3],
            seed=42):
            """
            Load an Equinox ensemble saved with eqx.tree_serialise_leaves.
            """
            key = jax.random.PRNGKey(seed)
            keys = jax.random.split(key, num_members)

            ensemble = []

            for i in range(num_members):
                path = os.path.join(model_dir, f"model_{i}.eqx")

                if not os.path.exists(path):
                    raise FileNotFoundError(f"Missing ensemble member: {path}")

                # Build a model with the same architecture.
                model_template = ClusterMLP(layer_sizes, keys[i])

                # Load saved parameters into that architecture.
                model = eqx.tree_deserialise_leaves(path, model_template)

                ensemble.append(model)

            return ensemble
        ensemble5 = load_ensemble()
        
        final_test_report(
            x_train = x_train,
            y_train = y_train,
            x_test = x_test,
            y_test = y_test,
            x_test_norm = x_test_norm,
            y_test_norm = y_test_norm,
            ensemble = ensemble5 ,
            mu_y = mu_y,
            std_y = std_y,
            predict_ensemble = predict_ensemble,
            denormalize = denormalize,
            combine_uncertainties =combine_uncertainties ,
            aleatoric_std_norm = aleatoric_std_norm ,
            likelihood_widths_df = likelihood_widths_df,
            labels=("f_bound", "sigma_v", "r_h"),
            save_dir="outputs/results",
        )
    if args.command == "run_inference":
        import pandas as pd
        import os
        import corner
        import matplotlib.pyplot as plt
        import numpy as np
        from src.inference import run_inference

        df = pd.read_csv("data/emulator_dataset.csv")
        test = df[df["split"] == "test"]
        x_test = test[["Q0", "a"]].values
        y_test = test[["f_bound", "sigma_v_km_s", "r_h_pc"]].values
        
        idx = 3

        y_obs = y_test[idx]
        true_theta = x_test[idx]

        posterior = run_inference(
            y_obs=y_obs,
            num_warmup=1000,
            num_samples=2000,
            seed=42,
        )

        print("\nTrue parameters:")
        print(f"Q0 true = {true_theta[0]}")
        print(f"a true  = {true_theta[1]}")

        print("\nPosterior mean:")
        print(posterior.mean())

        print("\nPosterior 16/50/84 percentiles:")
        print(posterior.quantile([0.16, 0.50, 0.84]))
        
        samples_array = posterior[["Q0", "a"]].to_numpy()

        fig = corner.corner(
            samples_array,
            labels=[r"$Q_0$", r"$a$"],
            truths=[
                true_theta[0],
                true_theta[1],
            ],
            quantiles=[0.16, 0.50, 0.84],
            show_titles=True,
            title_fmt=".3f",
        )

        plt.savefig(
            "outputs/figures/corner_parameter_recovery.png",
            dpi=200,
            bbox_inches="tight",
        )

        
           

if __name__ == "__main__":
    main()