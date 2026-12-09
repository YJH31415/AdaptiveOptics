"""Least-squares deformable-mirror controller."""

import numpy as np


def calculate_correction(
    reconstructed_wavefront_um: np.ndarray,
    influence_matrix: np.ndarray,
    gain: float = 0.7,
    regularization: float = 1e-3,
    max_command_um: float = 2.0,
) -> np.ndarray:
    """Find incremental mirror surface commands.

    Reflection doubles mirror surface displacement in optical path difference,
    so the fit solves 2 * influence_matrix * commands ~= -wavefront.
    """
    target = -reconstructed_wavefront_um.ravel()
    design = 2.0 * influence_matrix
    if regularization > 0:
        penalty = np.sqrt(regularization) * np.eye(design.shape[1])
        design = np.vstack([design, penalty])
        target = np.concatenate([target, np.zeros(design.shape[1])])

    commands, *_ = np.linalg.lstsq(design, target, rcond=None)
    commands *= float(np.clip(gain, 0.0, 1.0))
    return np.clip(commands, -max_command_um, max_command_um)
