"""Least-squares reconstruction of a coarse wavefront from slopes."""

import numpy as np
from scipy.ndimage import zoom


def _build_gradient_system(
    sx: np.ndarray,
    sy: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build finite-difference equations between neighboring lenslet centers.

    Sensor slopes are OPD gradients (metres of OPD per metre of pupil
    coordinate). Multiplying by the lenslet-center spacing converts them
    into OPD differences in metres.
    """
    rows, cols = sx.shape
    n = rows * cols
    equations: list[np.ndarray] = []
    values: list[float] = []
    spacing_m = 1.0 / cols  # normalized pupil diameter is 1 metre

    def index(r: int, c: int) -> int:
        return r * cols + c

    for r in range(rows):
        for c in range(cols - 1):
            if valid[r, c] and valid[r, c + 1]:
                equation = np.zeros(n)
                equation[index(r, c)] = -1.0
                equation[index(r, c + 1)] = 1.0
                equations.append(equation)
                values.append(float(0.5 * (sx[r, c] + sx[r, c + 1]) * spacing_m))

    for r in range(rows - 1):
        for c in range(cols):
            if valid[r, c] and valid[r + 1, c]:
                equation = np.zeros(n)
                equation[index(r, c)] = -1.0
                equation[index(r + 1, c)] = 1.0
                equations.append(equation)
                values.append(float(0.5 * (sy[r, c] + sy[r + 1, c]) * spacing_m))

    valid_flat = valid.ravel()
    if not np.any(valid_flat):
        raise ValueError("The wavefront sensor has no illuminated lenslets")

    # Slope measurements cannot recover piston. Constrain the mean over
    # illuminated lenslets to zero; unconstrained dark lenslets remain zero.
    gauge = np.zeros(n)
    gauge[valid_flat] = 1.0 / np.sqrt(np.count_nonzero(valid_flat))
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
    coarse_m, *_ = np.linalg.lstsq(matrix, measured, rcond=None)
    coarse_m = coarse_m.reshape(sx.shape)
    if np.any(valid):
        coarse_m -= np.mean(coarse_m[valid])

    # Convert the reconstructed optical path difference from metres to µm.
    coarse_um = coarse_m * 1e6
    factors = (output_size / coarse_um.shape[0], output_size / coarse_um.shape[1])
    reconstructed = zoom(coarse_um, factors, order=1)
    reconstructed = reconstructed[:output_size, :output_size]
    if reconstructed.shape != (output_size, output_size):
        padded = np.zeros((output_size, output_size))
        padded[: reconstructed.shape[0], : reconstructed.shape[1]] = reconstructed
        reconstructed = padded
    return reconstructed
