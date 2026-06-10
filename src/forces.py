import jax
import jax.numpy as jnp
from jax import lax
from jax import vmap

def pairwise_force(r_i, r_j, m_i, m_j, G, eps2):
    """Force on particle i from particle j
      G * m_i * m_j r_ij / (r + eps)**(3/2)
      """
    r_ij = r_j - r_i
    r = jnp.sqrt(jnp.sum(r_ij**2) + eps2)  # Softening
    force = G * m_i * m_j * r_ij / r**3
    return force

# vmap implementation
# - Once to vectorize over j (all particles acting on i)
# - Once to vectorize over i (all particles feeling forces)
# sum all
compute_forces_vectorized = lambda r,m, G ,eps2: jnp.sum(
    jax.vmap(
        lambda r_i, m_i : jax.vmap(
            pairwise_force, 
            in_axes=(None,0, None, 0, None, None))(r_i, r,m_i, m, G, eps2))
    (r,m), axis=1) 
    
@jax.jit
def leapfrog_step(state, dt, G, eps2):
    """One leapfrog timestep.

    state = (positions, velocities, masses)
    Returns: new_state (positions, velocities, masses)
    """
    positions, velocities, masses = state

    # Kick
    forces = compute_forces_vectorized(positions, masses, G, eps2)
    velocities = velocities + 0.5 * dt * forces / masses[:, None]
    # drift
    positions = positions + dt * velocities
    # Kick
    forces = compute_forces_vectorized(positions, masses, G, eps2)
    velocities = velocities + 0.5 * dt * forces / masses[:, None]
    new_state = (positions, velocities, masses)
    return new_state

@jax.jit
def gravitational_potential(positions, masses, G, eps2):
    """Total gravitational potential energy of N-body system
    with Plummer softening: U = -G*m1*m2 / sqrt(r^2 + eps^2)
    positions: (N, d)
    masses: (N,)
    
    """
    r_vec = positions[:, None, :] - positions[None, :, :]
    r = jnp.sqrt(jnp.sum(r_vec**2, axis=2) + eps2)
    
    # Outer product of masses (N, N)
    m_prod = masses[:, None] * masses[None, :]

    # Potential matrix
    U_matrix = -m_prod * G/ r

    # Remove self-interaction (diagonal) and double counting (lower)
    U_matrix = jnp.triu(U_matrix, k=1)
    U = jnp.sum(U_matrix)
   
    return U, U_matrix


def total_energy(positions, velocities, masses, G, eps2):
    """Kinetic + potential energy.

    Args:
        positions: (N, 3) array
        velocities: (N, 3) array
        masses: (N,) array
        G: Gravitational constant (CGS: 6.67e-8)
        eps2: Softening length squared (e.g., 1e20 cm^2 for typical clusters)
    """
    # Kinetic energy: T = (1/2) * sum(m * v^2)
    kinetic = 0.5 * jnp.sum(masses[:, None] * velocities**2)

    # Potential energy: U = -sum_{i<j} G*m_i*m_j / r_ij (with softening)
    potential, __ = gravitational_potential(positions, masses, G=G, eps2=eps2)

    return kinetic + potential


