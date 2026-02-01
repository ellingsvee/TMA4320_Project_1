"""Neural network model for PINN."""

from typing import Union

import jax
import jax.numpy as jnp
import numpy as np

from .config import Config


def init_nn_params(
    cfg: Config, key: jnp.ndarray | None = None, seed: int | None = None
) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
    """Initialize network parameters and learnable scalars."""
    if key is None:
        key = jax.random.key(cfg.seed if seed is None else seed)

    layers = cfg.layer_sizes

    # Split keys
    key, nn_key = jax.random.split(key, 2)

    # ---- Neural network parameters ----
    nn_keys = jax.random.split(nn_key, len(layers) - 1)
    nn_params = []

    for k, (din, dout) in zip(nn_keys, zip(layers[:-1], layers[1:])):
        w_key, _ = jax.random.split(k)
        scale = jnp.sqrt(2.0 / (din + dout))
        w = jax.random.normal(w_key, (din, dout)) * scale
        b = jnp.zeros(dout)
        nn_params.append((w, b))

    return nn_params


def init_pinn_params(cfg: Config, seed: int | None = None):
    """Initialize network parameters and learnable scalars."""
    key = jax.random.key(cfg.seed if seed is None else seed)
    key, nn_key, scalars_key = jax.random.split(key, 3)

    #######################################################################
    # Oppgave 5.1: Start
    #######################################################################

    nn_params = init_nn_params(cfg, key=nn_key)

    # Log-initialisering rundt cfg-verdier (positivitet via exp senere)
    eps = 1e-8
    alpha0 = float(cfg.alpha)
    k0 = float(cfg.k)
    h0 = float(cfg.h)

    # power kan ha ulikt navn i Config
    if hasattr(cfg, "power"):
        p0 = float(cfg.power)
    elif hasattr(cfg, "P"):
        p0 = float(cfg.P)
    elif hasattr(cfg, "source_power"):
        p0 = float(cfg.source_power)
    else:
        p0 = 1.0

    # Keys per scalar
    k_alpha, k_k, k_h, k_p = jax.random.split(scalars_key, 4)

    # IMPORTANT: shape (1,) som testen krever
    log_alpha = jnp.log(jnp.array(max(alpha0, eps))) + 0.01 * jax.random.normal(k_alpha, (1,))
    log_k     = jnp.log(jnp.array(max(k0, eps)))     + 0.01 * jax.random.normal(k_k, (1,))
    log_h     = jnp.log(jnp.array(max(h0, eps)))     + 0.01 * jax.random.normal(k_h, (1,))
    log_power = jnp.log(jnp.array(max(p0, eps)))     + 0.01 * jax.random.normal(k_p, (1,))

    pinn_params = {
        "nn": nn_params,
        "log_alpha": log_alpha,
        "log_k": log_k,
        "log_h": log_h,
        "log_power": log_power,
    }

    #######################################################################
    # Oppgave 5.1: Slutt
    #######################################################################

    return pinn_params


def forward(
    nn_params: list[tuple[jnp.ndarray, jnp.ndarray]],
    x: Union[jnp.ndarray, float],
    y: Union[jnp.ndarray, float],
    t: Union[jnp.ndarray, float],
    cfg: Config,
) -> jnp.ndarray:
    """Forward pass through the network.

    Args:
        params: Network parameters (just the list of (w, b) tuples)
        x, y, t: Input coordinates (scalars or arrays). Can mix scalars and arrays,
                 e.g., forward(params, x_array, y_array, t_scalar, cfg) will work.
        cfg: Configuration for normalization bounds

    Returns:
        Temperature prediction (scalar or array of shape (N,))
    """
    # Convert inputs to arrays and broadcast to common shape
    x = jnp.atleast_1d(x)
    y = jnp.atleast_1d(y)
    t = jnp.atleast_1d(t)

    # Broadcast all to the same shape
    x, y, t = jnp.broadcast_arrays(x, y, t)

    #######################################################################
    # Oppgave 4.1: Start
    #######################################################################

    x_norm = (x - cfg.x_min) / (cfg.x_max - cfg.x_min)
    y_norm = (y - cfg.y_min) / (cfg.y_max - cfg.y_min)
    t_norm = (t - cfg.t_min) / (cfg.t_max - cfg.t_min)

    h = jnp.stack([x_norm, y_norm, t_norm], axis=-1)

    # Hidden layers with tanh activation
    for w, b in nn_params[:-1]:
        h = jnp.tanh(h @ w + b)

    # Output layer (linear)
    w_out, b_out = nn_params[-1]
    out = (h @ w_out + b_out).squeeze()

    #######################################################################
    # Oppgave 4.1: Slutt
    #######################################################################

    return out


def predict_grid(
    nn_params: list[tuple[jnp.ndarray, jnp.ndarray]],
    x: jnp.ndarray | np.ndarray,
    y: jnp.ndarray | np.ndarray,
    t: jnp.ndarray | np.ndarray,
    cfg: Config,
) -> jnp.ndarray:
    """Predict temperature on full spatiotemporal grid.

    Args:
        nn_params: Network parameters (just the list of (w, b) tuples)
        x, y: Spatial coordinates (nx,), (ny,)
        t: Time points (nt,)
        cfg: Configuration

    Returns:
        T_pred: Predictions (nt, nx, ny)
    """

    nt, nx, ny = len(t), len(x), len(y)
    T_pred = jnp.zeros((nt, nx, ny))

    # Create meshgrid for spatial coordinates
    X, Y = jnp.meshgrid(x, y, indexing="ij")

    # Flatten to 1D arrays
    x_flat = X.ravel()
    y_flat = Y.ravel()

    for n in range(nt):
        # Vectorized forward pass (t[n] is broadcast automatically)
        T_flat = forward(nn_params, x_flat, y_flat, t[n], cfg)
        # Reshape back to grid
        T_pred_t = T_flat.reshape(nx, ny)
        T_pred = T_pred.at[n].set(T_pred_t)

    return T_pred
