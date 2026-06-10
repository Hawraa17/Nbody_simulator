from src.forces import leapfrog_step, gravitational_potential, total_energy
import numpy as np
import pandas as pd 
import jax 
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from scipy.stats import qmc
import matplotlib.pyplot as plt
# Check 2 body system energy results
        # positions_0 = jnp.array([[0, 0, 0], [1, 0, 0]], dtype= jnp.float64)
        # velocities_0 = jnp.array([[0, 0, 0],[0, 2*jnp.pi, 0]], dtype= jnp.float64)
        # masses = jnp.array([1.0, 3e-6], dtype= jnp.float64)    
        # G = 6.67e-8 # Gravitational constant (CGS)
        # eps2 = 1e-20
        # n_steps = 1000 # number of steps 
        # dt = 1e-3 # time step
        # initial_state = (positions_0, velocities_0, masses)
        # forces_validation(initial_state, n_steps, dt, G, eps2)s

def plummer_ic( a, Q0, N, seed,G= 1):
    """creates plummer initial conditions using 
    N : number of stars 
    a : plummer scale radius 
    Q0 : virial ratio
    
    sigma_1D^2(r) = GM/(6a) * (1 + r^2/a^2)^(-1/2)
    
    returns 
    masses (N,), positions (N,3), initial velocities (N,3)
    """
    
    masses = np.ones(N)/N
    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-12, 1-1e-12, size = N)
   
    r = a / jnp.sqrt(u**(-2.0/3.0) - 1.0)
    
    dir = rng.random(size=(N,3))
    dir /= np.linalg.norm(dir, axis=1, keepdims=True)
    r = np.array(r)
    positions = r[:, None] * dir
    # remove center of mass positions
    positions -= np.average(positions, axis= 0, weights = masses)
    
    r_new = np.linalg.norm(positions, axis=1) # shifted new r value
    M = np.sum(masses) 
    sigma2_1d = (G * M) / (6.0 * a) * (1.0 + (r_new*r_new)/(a*a))**(-0.5)
    sigma_1d = np.sqrt(sigma2_1d)  # shape (N,)
    # sigma_1d = np.array(sigma_1d)

    velocities = rng.normal(0.0, sigma_1d[:, None], size=(N, 3))
    # remove center of mass velocities
    velocities -= np.average(velocities, axis= 0, weights = masses)
    # kintetic Energy
    v2 = np.sum(velocities**2, axis=1)
    K = 0.5 * np.sum(masses * v2)
    # K = 0.5 * np.sum(masses[:, None] * np.sum(velocities**2, axis=1))
    # potential energy
    U, _ = gravitational_potential(positions, masses, G=G, eps2 =0 )
    
    velocities *= np.sqrt(Q0 / (K / abs(U)))
    return  positions, velocities, masses

def make_param(n_samples):
    """ Generate Q0 (virial ratios)
    and a (plummer scale radii)
    and split 
    training 70%
    validation and test 15% each
    """
    sampler = qmc.LatinHypercube(d=2)
    sample = sampler.random(n_samples)
    master_seed = 12345
    rng = np.random.default_rng(master_seed)
    
    Q0 = 0.5 + sample[:, 0] * (1.5 - 0.5) #Q0 range [0.2, 1.5]
    a  = 0.8 + sample[:, 1] * (1.4 - 0.8) #a range [0.8, 1.4] 
    seeds = rng.integers(1, 2**10, size= n_samples)
    df = pd.DataFrame({
        "Q0": Q0,
        "a": a,
        "seed": seeds
    })
    # plt.scatter(df["Q0"], df["a"])
    # splits
    df["split"] = "train"
    df.loc[int(0.7*n_samples):int(0.85*n_samples)-1, "split"] = "validation"
    df.loc[int(0.85*n_samples):, "split"] = "test"
    # for s in ["train", "validation", "test"]:
    #     subset = df[df["split"] == s]
    #     plt.scatter(subset["Q0"], subset["a"], label=s)

    # plt.legend()
    # plt.xlabel("Q0")
    # plt.ylabel("a")
    # plt.show()
    return df
@jax.jit
def run_simulation(initial_state, dt, n_steps, G=1.0, eps2=0.0):
    def step_fn(state, _):
        new_state = leapfrog_step(state, dt, G, eps2)
        return new_state, new_state

    final_state, _ = jax.lax.scan(
        step_fn,
        initial_state,
        n_steps
    )
    return final_state

