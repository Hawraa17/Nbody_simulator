
import jax
import jax.numpy as jnp
from jax import lax
from src.simulation import leapfrog_step, total_energy

def test_leapfrog_two_body_energy_conservation():
    masses = jnp.array([1.0, 1.0])
    positions_0 = jnp.array([
        [0, 0.0, 0.0],
        [ 1, 0.0, 0.0],
    ])
    velocities_0 = jnp.array([
        [0.0, 0, 0.0],
        [0.0,  0.5, 0.0],
    ])

    dt = 1e-3
    n_steps = 1000
    G = 1
    eps2 = 1e-3
    initial_state = (positions_0, velocities_0, masses)

    def scan_body(carry, _):
        new_state = leapfrog_step(carry, dt, G, eps2)
        pos, vel, _ = new_state
        return new_state, (pos, vel)

    _, (trajectory_pos, trajectory_vel) = lax.scan(
        scan_body,
        initial_state,
        jnp.arange(n_steps),
    )

    energies = jax.vmap(total_energy, in_axes=(0, 0, None, None, None))(
        trajectory_pos,
        trajectory_vel,
        masses, G, eps2
    )

    Ei = total_energy(positions_0, velocities_0, masses, G, eps2)
    max_relative_drift = jnp.max(jnp.abs((energies - Ei) / Ei))

    assert max_relative_drift < 1e-2    