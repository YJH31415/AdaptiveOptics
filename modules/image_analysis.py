"""Fourier-optics point-spread function calculations."""

import numpy as np

from config import WAVELENGTH_M


def generate_star_image(
    wavefront_um: np.ndarray,
    pupil: np.ndarray,
    wavelength_m: float = WAVELENGTH_M,
    oversampling: int = 2,
) -> np.ndarray:
    """Compute a normalized monochromatic PSF from pupil and OPD."""
    opd_m = wavefront_um * 1e-6
    phase = (2.0 * np.pi / wavelength_m) * opd_m
    pupil_field = pupil.astype(complex) * np.exp(1j * phase)
    padded_size = pupil_field.shape[0] * oversampling
    padded = np.zeros((padded_size, padded_size), dtype=complex)
    start = (padded_size - pupil_field.shape[0]) // 2
    padded[start:start + pupil_field.shape[0], start:start + pupil_field.shape[1]] = pupil_field
    amplitude = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
    intensity = np.abs(amplitude) ** 2
    peak = np.max(intensity)
    return intensity / peak if peak > 0 else intensity


def strehl_ratio(
    actual_psf: np.ndarray,
    ideal_psf: np.ndarray,
) -> float:
    """Peak-intensity ratio against the ideal PSF with the same pupil."""
    ideal_peak = float(np.max(ideal_psf))
    if ideal_peak <= 0:
        return 0.0
    return float(np.clip(np.max(actual_psf) / ideal_peak, 0.0, 1.0))
