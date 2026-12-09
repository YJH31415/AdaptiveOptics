"""Deformable mirror with Gaussian actuator influence functions."""

import numpy as np


def create_influence_matrix(
    size: int = 64,
    actuator_count: int = 8,
    sigma_fraction: float = 0.75,
) -> np.ndarray:
    """Return a (pixels, actuators) matrix of normalized Gaussian influences."""
    axis = np.linspace(-1.0, 1.0, size)
    xx, yy = np.meshgrid(axis, axis)
    actuator_axis = np.linspace(-0.82, 0.82, actuator_count)
    sigma = (2.0 / max(actuator_count - 1, 1)) * sigma_fraction
    columns = []
    for ay in actuator_axis:
        for ax in actuator_axis:
            influence = np.exp(-((xx - ax) ** 2 + (yy - ay) ** 2) / (2 * sigma**2))
            columns.append(influence.ravel())
    return np.column_stack(columns)


def deform_mirror(
    commands_um: np.ndarray,
    influence_matrix: np.ndarray,
    size: int = 64,
) -> np.ndarray:
    """Calculate physical mirror-surface displacement in micrometres."""
    surface = influence_matrix @ commands_um
    return surface.reshape(size, size)
