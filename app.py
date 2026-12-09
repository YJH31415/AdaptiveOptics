"""Streamlit adaptive optics simulator."""

import numpy as np
import streamlit as st

from config import GRID_SIZE, LENSLET_COUNT, ACTUATOR_COUNT
from modules.atmosphere import generate_atmosphere
from modules.wavefront_sensor import measure_wavefront
from modules.reconstruction import reconstruct_wavefront
from modules.deformable_mirror import create_influence_matrix, deform_mirror
from modules.controller import calculate_correction
from modules.image_analysis import generate_star_image, strehl_ratio
from utils.metrics import wavefront_rms, correction_percent
from utils.visualization import heatmap_figure, surface_figure

st.set_page_config(
    page_title="Adaptive Optics Simulator",
    page_icon="🔭",
    layout="wide",
)

st.title("🔭 Adaptive Optics Simulator")
st.caption(
    "A numerical demonstration of atmospheric turbulence, "
    "Shack–Hartmann sensing, wavefront reconstruction, and deformable-mirror correction."
)

with st.sidebar:
    st.header("Simulation controls")
    turbulence_um = st.slider(
        "Atmospheric turbulence (RMS OPD, µm)",
        min_value=0.05,
        max_value=1.00,
        value=0.35,
        step=0.05,
    )
    iterations = st.slider("Correction iterations", 1, 8, 4)
    sensor_noise = st.slider(
        "Sensor noise (µrad)", 0.0, 2.0, 0.15, 0.05
    )
    gain = st.slider("Controller gain", 0.1, 1.0, 0.7, 0.05)
    seed = st.number_input("Atmosphere seed", min_value=0, max_value=999999, value=31415)
    run = st.button("Generate atmosphere and correct", type="primary", use_container_width=True)
    st.caption("Grid: 64×64 · Lenslets: 8×8 · Mirror actuators: 8×8")

if run or "simulation" not in st.session_state:
    with st.spinner("Running wavefront sensing and closed-loop correction..."):
        atmosphere, pupil = generate_atmosphere(
            GRID_SIZE, turbulence_um, int(seed)
        )
        influence = create_influence_matrix(GRID_SIZE, ACTUATOR_COUNT)
        mirror_surface = np.zeros_like(atmosphere)
        residual = atmosphere.copy()
        last_sensor = None
        reconstructed = np.zeros_like(atmosphere)

        for step in range(iterations):
            last_sensor = measure_wavefront(
                residual,
                LENSLET_COUNT,
                noise_std_urad=sensor_noise,
                seed=int(seed) + step + 1,
            )
            reconstructed = reconstruct_wavefront(
                last_sensor["sx"],
                last_sensor["sy"],
                last_sensor["valid"],
                GRID_SIZE,
            )
            commands = calculate_correction(
                reconstructed,
                influence,
                gain=gain,
            )
            mirror_surface += deform_mirror(commands, influence, GRID_SIZE)
            residual = atmosphere + 2.0 * mirror_surface
            # Outside the pupil is not part of the optical wavefront.
            residual[~pupil] = 0.0

        ideal_psf = generate_star_image(np.zeros_like(atmosphere), pupil)
        before_psf = generate_star_image(atmosphere, pupil)
        after_psf = generate_star_image(residual, pupil)
        result = {
            "atmosphere": atmosphere,
            "pupil": pupil,
            "mirror": mirror_surface,
            "residual": residual,
            "reconstructed": reconstructed,
            "sensor": last_sensor,
            "before_psf": before_psf,
            "after_psf": after_psf,
            "ideal_psf": ideal_psf,
            "before_rms": wavefront_rms(atmosphere, pupil),
            "after_rms": wavefront_rms(residual, pupil),
            "before_strehl": strehl_ratio(before_psf, ideal_psf),
            "after_strehl": strehl_ratio(after_psf, ideal_psf),
        }
        st.session_state["simulation"] = result

result = st.session_state["simulation"]

st.subheader("Atmospheric wavefront and sensor")
col1, col2, col3 = st.columns(3)
with col1:
    st.plotly_chart(
        heatmap_figure(result["atmosphere"], "Atmospheric OPD", "µm"),
        use_container_width=True,
    )
with col2:
    st.plotly_chart(
        heatmap_figure(result["sensor"]["spot_dx_um"], "Shack–Hartmann X spot shift", "µm"),
        use_container_width=True,
    )
with col3:
    st.plotly_chart(
        heatmap_figure(result["sensor"]["spot_dy_um"], "Shack–Hartmann Y spot shift", "µm"),
        use_container_width=True,
    )

st.subheader("Wavefront reconstruction and deformable mirror")
col1, col2, col3 = st.columns(3)
with col1:
    st.plotly_chart(
        surface_figure(result["reconstructed"], "Reconstructed residual wavefront"),
        use_container_width=True,
    )
with col2:
    st.plotly_chart(
        surface_figure(result["mirror"], "Deformable mirror surface"),
        use_container_width=True,
    )
with col3:
    st.plotly_chart(
        surface_figure(result["residual"], "Residual OPD after correction"),
        use_container_width=True,
    )

st.subheader("Star image (point-spread function)")
img1, img2 = st.columns(2)
with img1:
    st.plotly_chart(
        heatmap_figure(result["before_psf"], "Before correction", "normalized intensity"),
        use_container_width=True,
    )
with img2:
    st.plotly_chart(
        heatmap_figure(result["after_psf"], "After correction", "normalized intensity"),
        use_container_width=True,
    )

st.subheader("Performance metrics")
m1, m2, m3, m4 = st.columns(4)
m1.metric("RMS before", f'{result["before_rms"]:.4f} µm')
m2.metric("RMS after", f'{result["after_rms"]:.4f} µm')
m3.metric(
    "RMS reduction",
    f'{correction_percent(result["before_rms"], result["after_rms"]):.1f}%',
)
m4.metric(
    "Strehl ratio",
    f'{result["before_strehl"]:.3f} → {result["after_strehl"]:.3f}',
)

with st.expander("Show numerical sensor data"):
    st.write("Valid lenslets")
    st.dataframe(result["sensor"]["valid"])
    st.write("X slopes (rad)")
    st.dataframe(result["sensor"]["sx"])
    st.write("Y slopes (rad)")
    st.dataframe(result["sensor"]["sy"])

st.info(
    "Educational model: the sensor uses subaperture-averaged wavefront gradients, "
    "and reconstruction is a finite-difference least-squares approximation. "
    "Piston is unobservable to a slope sensor. Real systems require calibrated "
    "optics, detector centroiding, temporal control, and noise modeling."
)
