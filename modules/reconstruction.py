"""Least-squares reconstruction of a coarse wavefront from slopes."""

import numpy as np
from scipy.ndimage import zoom


def _build_gradient_system(
    sx: np.ndarray,
    sy: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build finite-difference equations between neighboring lenslet centers."""
    rows, cols = sx.shape
    n = rows * cols
    equations: list[np.ndarray] = []
    values: list[float] = []

    def index(r: int, c: int) -> int:
        return r * cols + c

    # The slope at the midpoint of adjacent lenslets is approximated
    # by the average of the two local slope measurements.
    for r in range(rows):
        for c in range(cols - 1):
            if valid[r, c] and valid[r, c + 1]:
                equation = np.zeros(n)
                equation[index(r, c)] = -1.0
                equation[index(r, c + 1)] = 1.0
                equations.append(equation)
                values.append(float(0.5 * (sx[r, c] + sx[r, c + 1])))

    for r in range(rows - 1):
        for c in range(cols):
            if valid[r, c] and valid[r + 1, c]:
                equation = np.zeros(n)
                equation[index(r, c)] = -1.0
                equation[index(r + 1, c)] = 1.0
                equations.append(equation)
                values.append(float(0.5 * (sy[r, c] + sy[r + 1, c])))

    # Fix piston ambiguity by adding a zero-mean constraint.
    gauge = np.ones(n) / np.sqrt(n)
    equations.append(gauge)
    values.append(0.0)
    return np.vstack(equations), np.asarray(values)


def reconstruct_wavefront(
    sx: np.ndarray,
    sy: np.ndarray,
    valid: np.ndarray,
    output_size: int = 64,
) -> np.ndarray:
    """Reconstruct OPD in micrometres on a square output grid."""
    matrix, measured = _build_gradient_system(sx, sy, valid)
    coarse, *_ = np.linalg.lstsq(matrix, measured, rcond=None)
    coarse = coarse.reshape(sx.shape)
    coarse -= np.mean(coarse[valid]) if np.any(valid) else np.mean(coarse)

    factors = (output_size / coarse.shape[0], output_size / coarse.shape[1])
    reconstructed = zoom(coarse, factors, order=1)
    reconstructed = reconstructed[:output_size, :output_size]
    if reconstructed.shape != (output_size, output_size):
        padded = np.zeros((output_size, output_size))
        padded[: reconstructed.shape[0], : reconstructed.shape[1]] = reconstructed
        reconstructed = padded
    return reconstructed
