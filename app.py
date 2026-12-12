"""Local STEP inspector and learned CAD planning workbench."""

from pathlib import Path
import json
import tempfile

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from cadseq.geometry import mesh, LABELS
from cadseq.pipeline import infer

COLORS = ["#2f7fca", "#62bca3", "#e69a42", "#ce657a"]


def figure(shape, labels=None, confidence=None):
    v, f, ids = mesh(shape)
    kwargs = {}
    if confidence is not None:
        kwargs.update(
            intensity=confidence[ids],
            intensitymode="cell",
            colorscale="Viridis",
            cmin=0,
            cmax=1,
            colorbar=dict(title="Confidence"),
        )
    elif labels is not None:
        kwargs["facecolor"] = [COLORS[int(labels[i]) % 4] for i in ids]
    else:
        kwargs["color"] = "#6594b1"
    fig = go.Figure(
        go.Mesh3d(
            x=v[:, 0],
            y=v[:, 1],
            z=v[:, 2],
            i=f[:, 0],
            j=f[:, 1],
            k=f[:, 2],
            flatshading=True,
            **kwargs,
        )
    )
    fig.update_layout(
        height=500,
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            aspectmode="data",
            xaxis_title="x / mm",
            yaxis_title="y / mm",
            zaxis_title="z / mm",
        ),
    )
    return fig


st.set_page_config(page_title="B-Rep → CAD program", page_icon="⚙", layout="wide")
st.title("B-Rep → CAD program")
st.caption("Face graphs · candidate features · autoregressive sketch/extrude planning")
st.info(
    "Experimental coverage: XY rectangular plates and vertical circular bosses, pockets and holes. The downloadable weights are trained on procedural CAD. A plausible program is not proof of the original design history."
)
with st.sidebar:
    st.header("Input")
    upload = st.file_uploader("STEP solid", type=["step", "stp"])
    example = st.selectbox(
        "Or inspect a bundled example",
        sorted(p.name for p in Path("examples").glob("*.step")),
    )
    run = st.button("Recognize and plan", type="primary", use_container_width=True)
    st.caption("All processing runs locally. Units after STEP import: millimetres.")
    st.markdown(
        " · ".join(
            f':{["blue","green","orange","red"][i]}[{label}]'
            for i, label in enumerate(LABELS)
        )
    )
if run:
    try:
        if upload and upload.size > 10 * 2**20:
            raise ValueError("Please use a STEP file smaller than 10 MiB")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "upload.step" if upload else Path("examples") / example
            if upload:
                path.write_bytes(upload.getvalue())
            with st.spinner("Parsing geometry and evaluating both networks…"):
                result, shape, reconstruction, graph = infer(path)
        st.session_state["prediction"] = (result, shape, reconstruction, graph)
    except Exception as e:
        st.error(str(e))
if "prediction" in st.session_state:
    result, shape, reconstruction, graph = st.session_state["prediction"]
    labels = np.array([LABELS.index(f["predicted_class"]) for f in result["faces"]])
    conf = np.array([f["confidence"] for f in result["faces"]])
    a, b, c, d = st.columns(4)
    a.metric("Faces", len(labels))
    b.metric("Candidate instances", len(result["instances"]))
    c.metric("Solid IoU", f"{result.get('reconstruction_solid_iou',0):.3f}")
    d.metric("Execution", "Valid" if result["execution_success"] else "Failed")
    tabs = st.tabs(
        [
            "Geometry",
            "Face recognition",
            "Feature graph",
            "CAD program",
            "Experiment results",
        ]
    )
    with tabs[0]:
        left, right = st.columns(2)
        with left:
            st.subheader("Input solid")
            st.plotly_chart(figure(shape), use_container_width=True)
        with right:
            st.subheader("Executed prediction")
            if reconstruction is not None:
                st.plotly_chart(figure(reconstruction), use_container_width=True)
            else:
                st.error(result.get("error", "No valid solid"))
    with tabs[1]:
        left, right = st.columns(2)
        with left:
            st.plotly_chart(figure(shape, labels=labels), use_container_width=True)
        with right:
            st.plotly_chart(figure(shape, confidence=conf), use_container_width=True)
            st.caption(
                "Softmax confidence is uncalibrated, especially outside the training geometry families."
            )
        st.dataframe(
            [
                {
                    k: v
                    for k, v in f.items()
                    if k
                    in [
                        "i",
                        "surface",
                        "predicted_class",
                        "confidence",
                        "area_mm2",
                        "radius_mm",
                    ]
                }
                for f in result["faces"]
            ],
            use_container_width=True,
        )
    with tabs[2]:
        groups = result["instances"]
        n = len(groups)
        angles = np.arange(n) * 2 * np.pi / max(n, 1)
        pos = np.c_[np.cos(angles), np.sin(angles)]
        edges = []
        for i in range(n):
            for j in range(i):
                if result["instance_relations"][i][j]:
                    edges.extend([pos[i], pos[j], [None, None]])
        fig = go.Figure()
        if edges:
            e = np.array(edges, dtype=object)
            fig.add_trace(
                go.Scatter(
                    x=e[:, 0],
                    y=e[:, 1],
                    mode="lines",
                    line=dict(color="#b5bcc4"),
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=pos[:, 0],
                y=pos[:, 1],
                mode="markers+text",
                text=[
                    f"{i}: {len(g['face_indices'])} faces" for i, g in enumerate(groups)
                ],
                textposition="top center",
                marker=dict(size=22, color="#2f7fca"),
            )
        )
        fig.update_layout(
            showlegend=False, xaxis_visible=False, yaxis_visible=False, height=420
        )
        st.plotly_chart(fig, use_container_width=True)
        st.json(groups, expanded=False)
    with tabs[3]:
        if result.get("operations"):
            st.dataframe(
                [
                    {
                        "step": i,
                        "operation": op["type"],
                        "parameters / mm": json.dumps(op["params"]),
                        "depends_on": str(op["depends_on"]),
                    }
                    for i, op in enumerate(result["operations"])
                ],
                use_container_width=True,
            )
        st.caption(
            "Dependencies are grammar-derived references, not a learned dependency predictor. Solid IoU compares geometry after executing the generated parameters."
        )
        st.download_button(
            "Download prediction JSON",
            json.dumps(result, indent=2),
            file_name="prediction.json",
            mime="application/json",
        )
    with tabs[4]:
        path = Path("reports/RESULTS.md")
        st.markdown(
            path.read_text(encoding="utf-8")
            if path.exists()
            else "Run the evaluation commands to generate the report."
        )
else:
    st.markdown(
        "Upload a solid or choose an example, then run the two-stage pipeline. The result includes face probabilities, separate candidate instances, typed parameters and an executable geometry comparison."
    )
