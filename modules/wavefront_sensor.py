"""Simplified virtual Shack-Hartmann wavefront sensor."""

import numpy as np


def measure_wavefront(
    wavefront_um: np.ndarray,
    lenslet_count: int = 8,
    noise_std_urad: float = 0.0,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Measure subaperture-averaged slopes from an OPD screen.

    The returned slopes are dimensionless (approximately radians).
    A real Shack-Hartmann sensor converts these slopes into focal-spot
    displacements: delta_x = focal_length * slope_x.
    """
    if wavefront_um.ndim != 2 or wavefront_um.shape[0] != wavefront_um.shape[1]:
        raise ValueError("wavefront_um must be a square 2D array")
    size = wavefront_um.shape[0]
    if size % lenslet_count != 0:
        raise ValueError("grid size must be divisible by lenslet_count")

    # Convert micrometres of OPD to metres before taking spatial gradients.
    opd_m = wavefront_um * 1e-6
    pixel_pitch_m = 1.0 / size  # normalized pupil coordinate
    grad_y, grad_x = np.gradient(opd_m, pixel_pitch_m, pixel_pitch_m)

    block = size // lenslet_count
    sx = np.zeros((lenslet_count, lenslet_count), dtype=float)
    sy = np.zeros_like(sx)
    valid = np.zeros_like(sx, dtype=bool)

    # A lenslet is considered illuminated if its center lies in the pupil.
    yy, xx = np.indices(wavefront_um.shape)
    center = (size - 1) / 2
    pupil = (xx - center) ** 2 + (yy - center) ** 2 <= (size * 0.46) ** 2

    for row in range(lenslet_count):
        for col in range(lenslet_count):
            ys = slice(row * block, (row + 1) * block)
            xs = slice(col * block, (col + 1) * block)
            local_mask = pupil[ys, xs]
            if np.mean(local_mask) < 0.35:
                continue
            sx[row, col] = np.mean(grad_x[ys, xs][local_mask])
            sy[row, col] = np.mean(grad_y[ys, xs][local_mask])
            valid[row, col] = True

    if noise_std_urad > 0:
        rng = np.random.default_rng(seed)
        sigma = noise_std_urad * 1e-6
        sx[valid] += rng.normal(0, sigma, np.count_nonzero(valid))
        sy[valid] += rng.normal(0, sigma, np.count_nonzero(valid))

    # Display-equivalent focal spot displacement, in micrometres,
    # for a 20 mm lenslet focal length.
    spot_dx_um = sx * 0.02 * 1e6
    spot_dy_um = sy * 0.02 * 1e6
    return {
        "sx": sx,
        "sy": sy,
        "valid": valid,
        "spot_dx_um": spot_dx_um,
        "spot_dy_um": spot_dy_um,
    }
