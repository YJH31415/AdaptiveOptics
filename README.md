# Adaptive Optics Simulator

A browser-based educational adaptive-optics simulator built with Python and Streamlit.

## Features

- Spatially correlated atmospheric phase-screen generation using a Kolmogorov-like power spectrum
- Virtual Shack–Hartmann wavefront sensor (8 × 8 lenslet array)
- Least-squares wavefront reconstruction from measured slopes
- Deformable mirror model with Gaussian actuator influence functions
- Iterative closed-loop correction
- Fourier-optics point-spread function (PSF) visualization
- RMS wavefront error and Strehl-ratio metrics

> This is an educational numerical model, not a calibrated instrument simulator. The wavefront sensor uses subaperture-averaged gradients and the reconstruction uses a finite-difference approximation on the lenslet grid.

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL printed by Streamlit (usually http://localhost:8501).

## Model and units

- Wavefront values are optical path difference (OPD), displayed in micrometres.
- The deformable-mirror command is physical surface displacement. Reflection doubles its contribution to OPD: corrected OPD = atmosphere OPD + 2 × mirror surface.
- The Shack–Hartmann sensor measures local wavefront slopes. Spot displacement is proportional to slope and lenslet focal length.
- A wavefront's piston (constant offset) cannot be recovered from slope measurements; the reconstruction therefore fixes the mean wavefront to zero.
- Strehl ratio is estimated from the peak of the simulated PSF relative to the ideal pupil PSF.

## Project layout

```text
app.py
config.py
modules/
  atmosphere.py
  wavefront_sensor.py
  reconstruction.py
  deformable_mirror.py
  controller.py
  image_analysis.py
utils/
  metrics.py
  visualization.py
```

## Limitations

The model uses a single frozen phase screen, a simplified Shack–Hartmann measurement model, finite actuator count, and a static iterative correction loop. It does not model photon noise, detector centroiding, temporal servo dynamics, scintillation, multi-layer turbulence, or a specific telescope's calibrated influence matrix.
