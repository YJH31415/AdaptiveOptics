"""Plotly figure helpers."""

import numpy as np
import plotly.graph_objects as go


def heatmap_figure(data: np.ndarray, title: str, colorbar_title: str = ""):
    fig = go.Figure(
        data=go.Heatmap(
            z=data,
            colorscale="RdBu",
            zmid=0,
            colorbar={"title": colorbar_title},
        )
    )
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=45, b=10), height=300)
    return fig


def surface_figure(data: np.ndarray, title: str):
    fig = go.Figure(
        data=go.Surface(z=data, colorscale="RdBu", showscale=False)
    )
    fig.update_layout(
        title=title,
        margin=dict(l=0, r=0, t=45, b=0),
        height=330,
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="OPD (µm)",
            aspectratio=dict(x=1, y=1, z=0.35),
        ),
    )
    return fig
