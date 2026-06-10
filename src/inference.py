import os
import json
import numpy as np
import pandas as pd

import jax
import jax.numpy as jnp
import equinox as eqx

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

from src.emulator import ClusterMLP, normalize, denormalize


LABELS = ("f_bound", "sigma_v", "r_h")


def load_ensemble(model_dir="outputs/models", num_members=5, layer_sizes=[2, 64, 64, 3]):
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, num_members)

    ensemble = []

    for i in range(num_members):
        model_path = os.path.join(model_dir, f"model_{i}.eqx")

        template = ClusterMLP(layer_sizes, keys[i])
        model = eqx.tree_deserialise_leaves(model_path, template)

        ensemble.append(model)

    return ensemble


def load_stats(path="outputs/results/normalization_stats.npz"):
    stats = np.load(path)

    mu_x = jnp.asarray(stats["mu_x"])
    std_x = jnp.asarray(stats["std_x"])
    mu_y = jnp.asarray(stats["mu_y"])
    std_y = jnp.asarray(stats["std_y"])

    return mu_x, std_x, mu_y, std_y


def load_likelihood_sigma(path="outputs/results/likelihood_widths.json"):
    with open(path, "r") as f:
        widths = json.load(f)

    return jnp.array([
        widths["f_bound"],
        widths["sigma_v"],
        widths["r_h"],
    ])


def emulator_mean(theta, ensemble, mu_x, std_x, mu_y, std_y):
    """
    theta = [Q0, a]
    returns predicted [f_bound, sigma_v, r_h]
    """
    theta_norm = normalize(theta, mu_x, std_x)

    preds_norm = jnp.stack([
        model(theta_norm) for model in ensemble
    ])

    mean_norm = jnp.mean(preds_norm, axis=0)
    mean = denormalize(mean_norm, mu_y, std_y)

    return mean


def model(y_obs, ensemble, mu_x, std_x, mu_y, std_y, likelihood_sigma):
    Q0 = numpyro.sample("Q0", dist.Uniform(0.2, 1.5))
    a = numpyro.sample("a", dist.Uniform(0.8, 1.4))

    theta = jnp.array([Q0, a])

    y_pred = emulator_mean(theta, ensemble, mu_x, std_x, mu_y, std_y)

    numpyro.sample(
        "obs",
        dist.Normal(y_pred, likelihood_sigma).to_event(1),
        obs=y_obs,
    )


def run_inference(
    y_obs,
    num_warmup=1000,
    num_samples=2000,
    seed=0,
    save_dir="outputs/results",
):
    os.makedirs(save_dir, exist_ok=True)

    ensemble = load_ensemble()
    mu_x, std_x, mu_y, std_y = load_stats()
    likelihood_sigma = load_likelihood_sigma()

    kernel = NUTS(model)

    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
    )

    rng_key = jax.random.PRNGKey(seed)

    mcmc.run(
        rng_key,
        y_obs=jnp.asarray(y_obs),
        ensemble=ensemble,
        mu_x=mu_x,
        std_x=std_x,
        mu_y=mu_y,
        std_y=std_y,
        likelihood_sigma=likelihood_sigma,
    )

    samples = mcmc.get_samples()

    posterior = pd.DataFrame({
        "Q0": np.asarray(samples["Q0"]),
        "a": np.asarray(samples["a"]),
    })

    posterior.to_csv(
        os.path.join(save_dir, "posterior_samples.csv"),
        index=False,
    )

    print(mcmc.print_summary())

    return posterior