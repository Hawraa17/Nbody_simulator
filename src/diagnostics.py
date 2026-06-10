import jax
import jax.numpy as jnp
from jax import lax
from jax import vmap
jax.config.update("jax_enable_x64", True) 
import matplotlib.pyplot as plt
from src.forces import pairwise_force, compute_forces_vectorized, leapfrog_step, gravitational_potential, total_energy

def energy_validation(initial_state, n_steps, dt, G, eps2):
    pos, vel, masses = initial_state
    def scan_body(carry, t):
        """Body function for lax.scan.

        carry: state that persists (positions, velocities, masses)
        t: iteration counter (can use for diagnostics)

        Returns: new_state, output_to_stack 
        """
        state = carry
        new_state = leapfrog_step(state, dt,G, eps2)

        positions, velocities, _ = new_state  
        return new_state, (positions, velocities) # only pass positions and velocities

    # Integrate

    final_state, (trajectory_pos, trajectory_vel)= lax.scan(
        scan_body,
        initial_state,
        jnp.arange(n_steps)
    )
    # Compute energy at each timestep
    energies = jax.vmap(total_energy, in_axes=(0, 0, None, None, None))(
        trajectory_pos,
        trajectory_vel,
        masses,
        G,
        eps2
    )

    # Check conservation
    initial_energy = energies[0]
    energy_drift = jnp.abs(energies - initial_energy) / jnp.abs(initial_energy)

    print(f"Initial energy: {initial_energy:.6e} ")
    print(f"Final energy: {energies[-1]:.6e} ")
    print(f"Max relative drift: {jnp.max(energy_drift):.2e}")
    print(f"Mean relative drift: {jnp.mean(energy_drift):.2e}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(energies / energies[0])
    plt.axhline(1.0, color='k', linestyle='--', alpha=0.3)
    plt.ylabel('E(t) / E(0)')
    plt.xlabel('Timestep')
    plt.title('Energy Conservation')

    plt.subplot(1, 2, 2)
    plt.semilogy(energy_drift)
    plt.ylabel('|ΔE| / E₀')
    plt.xlabel('Timestep')
    plt.title('Relative Energy Drift (log scale)')
    plt.tight_layout()
    plt.savefig('outputs/figures/energy_diagnostics.png')


    grad_fn = jax.grad(gravitational_potential, argnums=0, has_aux=True)
    compute_forces_autodiff, mat = grad_fn(pos, masses, G, eps2)
    # Compare to  analytical forces
    forces_analytical = compute_forces_vectorized(pos, masses, G, eps2)
    forces_autodiff = -compute_forces_autodiff

    # should agree to machine precision
    difference = jnp.max(jnp.abs(forces_analytical - forces_autodiff))
    print(f"Force difference: {difference:.2e}")  # Should be ~1e-15
    

    