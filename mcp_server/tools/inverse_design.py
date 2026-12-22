"""Inverse design engine: gradient descent with JAX autodiff on an analytic waveguide model."""
import threading
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from mcp_server.config import MATERIAL_INDEX
from mcp_server.schemas.waveguide import InverseDesignInput, InverseDesignOutput

# Squared error below which the target counts as reached.
CONVERGENCE_TOL = 1e-8
# Fixed-size loss buffer inside the compiled loop; matches the schema's
# max_iterations upper bound so one compilation serves every request.
HISTORY_CAPACITY = 5000
# At most this many loss samples are returned to the caller.
MAX_HISTORY_POINTS = 200


def _waveguide_model(params: dict, wavelength_um) -> dict:
    """Differentiable analytic waveguide model (closed-form V-number heuristics)."""
    width = params["width_um"]
    height_um = params["height_nm"] / 1000.0
    n_core = MATERIAL_INDEX["SiN"]
    n_clad = MATERIAL_INDEX["SiO2"]

    V = (2 * jnp.pi / wavelength_um) * height_um * jnp.sqrt(n_core**2 - n_clad**2)
    n_eff_approx = n_clad + (n_core - n_clad) * (1 - jnp.exp(-V / 2))

    V_width = (2 * jnp.pi / wavelength_um) * width * jnp.sqrt(n_core**2 - n_clad**2)
    confinement = 1 - jnp.exp(-V_width / 2)

    prop_loss = 0.1 + 2.0 * (1 - confinement) ** 2
    insertion_loss = 0.5 * (1 - confinement) + prop_loss * 0.1
    coupling_eff = confinement * jnp.exp(-insertion_loss / 10)

    return {
        "n_eff": n_eff_approx,
        "confinement": confinement,
        "propagation_loss": prop_loss,
        "insertion_loss": insertion_loss,
        "coupling_efficiency": coupling_eff,
    }


def _denormalize(p, bounds):
    """Map [0, 1]^2 optimizer coordinates onto the (width_um, height_nm) bounds."""
    return {
        "width_um": bounds[0] + p[0] * (bounds[1] - bounds[0]),
        "height_nm": bounds[2] + p[1] * (bounds[3] - bounds[2]),
    }


def _loss(target_metric: str, p, target_value, wavelength_um, bounds):
    predicted = _waveguide_model(_denormalize(p, bounds), wavelength_um)[target_metric]
    return (predicted - target_value) ** 2


def _descend(target_metric: str, p0, target_value, wavelength_um, bounds,
             learning_rate, max_iterations):
    """Projected gradient descent as one compiled loop.

    Running the whole descent on-device avoids a host round-trip per
    iteration. Returns (p, loss history buffer, iterations run, converged).
    """
    loss_and_grad = jax.value_and_grad(partial(_loss, target_metric))

    def cond(state):
        i, _, _, done = state
        return jnp.logical_and(i < max_iterations, jnp.logical_not(done))

    def body(state):
        i, p, history, _ = state
        loss_val, grads = loss_and_grad(p, target_value, wavelength_um, bounds)
        history = history.at[i].set(loss_val)
        done = loss_val < CONVERGENCE_TOL
        p_next = jnp.where(done, p, jnp.clip(p - learning_rate * grads, 0.0, 1.0))
        return i + 1, p_next, history, done

    history0 = jnp.full((HISTORY_CAPACITY,), jnp.nan)
    return jax.lax.while_loop(cond, body, (0, p0, history0, False))


def _sample_history(history: np.ndarray, max_points: int = MAX_HISTORY_POINTS) -> tuple[list[float], int]:
    """Thin a long loss trace to at most max_points, always keeping the last value."""
    if len(history) <= max_points:
        return [float(v) for v in history], 1
    stride = -(-len(history) // max_points)  # ceil division
    sampled = list(history[::stride])
    if (len(history) - 1) % stride:
        sampled.append(history[-1])
    return [float(v) for v in sampled], stride


class InverseDesigner:
    """Differentiable waveguide surrogate optimized with JAX gradients."""

    def __init__(self):
        # One compiled descent per metric. Target, wavelength, bounds, learning
        # rate and iteration cap are traced arguments, so later requests reuse
        # the compilation instead of paying for it on every call.
        self._compiled = {}
        self._lock = threading.Lock()

    def _compiled_descent(self, target_metric: str):
        with self._lock:
            if target_metric not in self._compiled:
                self._compiled[target_metric] = jax.jit(partial(_descend, target_metric))
            return self._compiled[target_metric]

    def optimize(self, inputs: InverseDesignInput) -> InverseDesignOutput:
        """Run gradient-based inverse design optimization."""
        wavelength_um = inputs.wavelength_nm / 1000.0
        # Optimizing in [0, 1]-normalized coordinates lets both parameters share
        # one well-conditioned learning rate regardless of their units.
        bounds = jnp.array([*inputs.width_range_um, *inputs.height_range_nm])
        descend = self._compiled_descent(inputs.target_metric)

        iterations, p, history, converged = descend(
            jnp.array([0.5, 0.5]), inputs.target_value, wavelength_um, bounds,
            inputs.learning_rate, inputs.max_iterations,
        )
        iterations = int(iterations)
        trace, stride = _sample_history(np.asarray(history)[:iterations])

        params = _denormalize(p, bounds)
        achieved = float(_waveguide_model(params, wavelength_um)[inputs.target_metric])

        return InverseDesignOutput(
            optimized_width_um=float(params["width_um"]),
            optimized_height_nm=float(params["height_nm"]),
            achieved_value=achieved,
            convergence_history=trace,
            history_stride=stride,
            iterations=iterations,
            converged=bool(converged),
        )
