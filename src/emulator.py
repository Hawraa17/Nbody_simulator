import jax
import jax.numpy as jnp
import equinox as eqx
import optax

def get_normalization_stats(data):
    """Computes mean and std for a dataset along the batch axis."""
    mu = jnp.mean(data, axis=0)
    # Use a small epsilon to avoid division by zero if std is zero
    std = jnp.std(data, axis=0) + 1e-8
    return mu, std

def normalize(data, mu, std):
    """Standardizes data using provided mean and std."""
    return (data - mu) / std

def denormalize(norm_data, mu, std):
    """Converts normalized data back to physical units."""
    return (norm_data * std) + mu

class ClusterMLP(eqx.Module):
    layers : list[eqx.nn.Linear] 
    def __init__(self, layer_sizes, key):
        self.layers = []
        
        for (fan_in, fan_out) in zip(layer_sizes[:-1], layer_sizes[1:]):
            key, subkey = jax.random.split(key)
            self.layers.append(
                eqx.nn.Linear(fan_in, fan_out, key = subkey))
            
    def __call__(self, x): 
        a = x
        for layer in self.layers[:-1]:
            a= jax.nn.relu(layer(a))
            
        a = self.layers[-1](a)
        return a 

def loss_fn(model,x ,y):
    pred = jax.vmap(model)(x)
    return jnp.mean((pred-y)**2)

@eqx.filter_jit
def make_step(model, opt_state, x, y, optimizer):
    loss, grad = eqx.filter_value_and_grad(loss_fn)(model,x,y)
    updates, opt_state = optimizer.update(grad, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss

