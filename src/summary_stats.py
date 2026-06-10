import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


def data_validation(df):
    """
    Validation checks based on initial conditions and integration
    

    High f_bound     -> much of system survived
    Low f_bound      -> mostly disrupted

    High sigma_v     -> dynamically hotter / more energetic
    Low sigma_v      -> dynamically colder

    Low r_h          -> compact / concentrated
    High r_h         -> expanded / diffuse

    high sigma_ratio    -> not virialized / bad bound selection
    low sigma_ratio     -> too cold / inconsistent

    Expected bounds :
    f_bound:      0.05 to 1.0
    sigma_v:      0.1 to 10 km/s
    r_h:          0.1 to 10.0 pc
    sigma_ratio:  ~1 
    """


    os.makedirs("outputs/figures", exist_ok=True)

    # Virial consistency estimate
    
    df["virial_sigma_est"] = np.sqrt(df["f_bound"] / (6 * df["r_h"]))
    df["sigma_ratio"] = df["sigma_v"] / df["virial_sigma_est"]

    
    # Figure 1: 
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    # 1. Bound fraction vs Q0
    axs[0, 0].scatter(df["Q0"], df["f_bound"])
    axs[0, 0].set_xlabel("Initial virial ratio $Q_0$")
    axs[0, 0].set_ylabel("Bound fraction $f_\\mathrm{bound}$")
    axs[0, 0].set_title("Bound fraction")

    # 2. Velocity dispersion vs Q0
    axs[0, 1].scatter(df["Q0"], df["sigma_v_km_s"])
    axs[0, 1].set_xlabel("Initial virial ratio $Q_0$")
    axs[0, 1].set_ylabel("Velocity dispersion $\\sigma_v$ [km/s]")
    axs[0, 1].set_title("Bound-population velocity dispersion")

    # 3. Half-mass radius vs Q0
    axs[1, 0].scatter(df["Q0"], df["r_h_pc"])
    axs[1, 0].set_xlabel("Initial virial ratio $Q_0$")
    axs[1, 0].set_ylabel("Half-mass radius $r_h$ [pc]")
    axs[1, 0].set_title("Cluster spatial concentration")

    # 4. Virial consistency vs r_h
    axs[1, 1].scatter(df["r_h_pc"], df["sigma_ratio"])
    axs[1, 1].axhline(1.0, linestyle="--")
    axs[1, 1].set_xlabel("Half-mass radius $r_h$ [pc]")
    axs[1, 1].set_ylabel("$\\sigma_v / \\sigma_\\mathrm{virial}$")
    axs[1, 1].set_title("Virial consistency")

    labels = ["(a)", "(b)", "(c)", "(d)"]

    for ax, label in zip(axs.flat, labels):
        ax.text(
            0.03, 0.95, label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            va="top",
            ha="left"
        )
    plt.tight_layout()
    plt.savefig("outputs/figures/data_summary_4panel.png", dpi=300)
    plt.close()


    
    # Figure 2: energy-concentration relation
    
    plt.figure(figsize=(6, 5))
    plt.scatter(df["r_h_pc"], df["sigma_v_km_s"])
    plt.xlabel("Half-mass radius $r_h$ [pc]")
    plt.ylabel("Velocity dispersion $\\sigma_v$ [km/s]")
    plt.title("Energy-concentration relation")
    plt.tight_layout()
    plt.savefig("outputs/figures/energy_concentration.png", dpi=300)
    plt.close()
    
    
    train = df[df["split"] == "train"]
    x_train = train[["Q0", "a"]].values
    y_train = train[["f_bound", "sigma_v_km_s", "r_h_pc"]].values
            
    df2 = pd.DataFrame({
        "Q0": x_train[:, 0],
        "a": x_train[:, 1],
        "f_bound": y_train[:, 0],
        "sigma_v": y_train[:, 1],
        "r_h": y_train[:, 2],
    })
    print(df2.corr())