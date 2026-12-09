"""Generate spatially correlated atmospheric optical-path screens."""

import numpy as np
from scipy.ndimage import gaussian_filter


def pupil_mask(size: int) -> np.ndarray:
    """Return a centered circular telescope pupil."""
    y, x = np.indices((size, size), dtype=float)
    center = (size - 1) / 2
    radius = size * 0.46
    return (x - center) ** 2 + (y - center) ** 2 <= radius**2


def generate_atmosphere(
    size: int = 64,
    strength_um: float = 0.35,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a Kolmogorov-like OPD screen in micrometres.

    A random Fourier screen is weighted by an approximate f^(-11/3)
    phase power spectrum. The result is normalized to the requested
    in-pupil RMS, so the strength slider has a predictable meaning.
    """
    if size < 16:
        raise ValueError("size must be at least 16")
    if strength_um < 0:
        raise ValueError("strength_um cannot be negative")

    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)
    fx = np.fft.fftfreq(size)
    kx, ky = np.meshgrid(fx, fy)
    k2 = kx**2 + ky**2
    k2[0, 0] = np.inf

    # The square root of the phase PSD weights Fourier amplitudes.
    spectrum_amplitude = (k2 + (1.0 / size) ** 2) ** (-11.0 / 12.0)
    white = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    screen = np.fft.ifft2(white * spectrum_amplitude).real

    # Suppress a small amount of pixel-scale noise while retaining
    # the broad, correlated structure of atmospheric turbulence.
    screen = gaussian_filter(screen, sigma=0.7)
    mask = pupil_mask(size)
    screen -= np.mean(screen[mask])
    rms = np.sqrt(np.mean(screen[mask] ** 2))

    if rms > 0 and strength_um > 0:
        screen *= strength_um / rms
    else:
        screen[:] = 0.0

    screen[~mask] = 0.0
    return screen.astype(float), mask
