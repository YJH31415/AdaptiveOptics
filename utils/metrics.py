"""Wavefront quality metrics."""

import numpy as np


def wavefront_rms(wavefront_um: np.ndarray, pupil: np.ndarray) -> float:
    """Return piston-removed RMS OPD in micrometres inside the pupil."""
    values = wavefront_um[pupil]
    if values.size == 0:
        return 0.0
    values = values - np.mean(values)
    return float(np.sqrt(np.mean(values**2)))


def correction_percent(before_um: float, after_um: float) -> float:
    if before_um <= 1e-12:
        return 0.0
    return float((1.0 - after_um / before_um) * 100.0)
