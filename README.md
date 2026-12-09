# Adaptive Optics Simulator

**Live website:** https://yjh31415.github.io/AdaptiveOptics/

A browser-native educational adaptive-optics simulator. It uses HTML, CSS, and JavaScript and is hosted by GitHub Pages. No Python server or build step is required.

## Run / deploy

1. Open the repository **Settings → Pages**.
2. Under **Build and deployment**, select **Deploy from a branch**.
3. Choose branch **main** and folder **/(root)**, then Save.
4. Open https://yjh31415.github.io/AdaptiveOptics/ after the Pages deployment finishes.

The root `index.html` is the website entry point.

## Included demonstrations

- Correlated atmospheric optical-path distortion
- Virtual 8 × 8 Shack–Hartmann-style subaperture slope display
- Coarse wavefront reconstruction
- Gaussian influence-function deformable mirror with 8 × 8 actuators
- Reflection doubles mirror surface displacement in optical path difference
- Fourier-optics PSF via a 2D fast Fourier transform
- RMS wavefront error and Strehl-ratio estimate

## Scientific scope

This is a simplified educational model. The phase screen is generated from multi-scale correlated random fields rather than a calibrated atmospheric turbulence generator. The sensor visualizes subaperture-averaged slopes, reconstruction is approximate, and the mirror uses Gaussian actuator influence functions. It is not a substitute for a laboratory AO control system.
