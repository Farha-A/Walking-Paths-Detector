"""
Walking Paths Detector — Streamlit web app
==========================================
Upload a video, watch detection progress, preview the result,
and download the annotated output — all from the browser.

Run with:
    streamlit run app.py
"""

import pathlib
import tempfile

import streamlit as st

from pipeline import DEFAULT_CONF, DEFAULT_TRACKER, DEFAULT_WEIGHTS, load_model

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Walking Paths Detector",
    page_icon="🚶",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")

    conf_threshold = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONF,
        step=0.05,
        help="Detections below this score are ignored.",
    )

    st.markdown("---")
    st.caption(
        "**Model:** YOLOv12-nano  \n"
        "**Tracker:** BoT-SORT  \n"
        "Paths are drawn as coloured trails connecting each person's "
        "bottom-centre bounding-box point over time."
    )

# ---------------------------------------------------------------------------
# Model — loaded once and cached across sessions
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading YOLO model…")
def get_model():
    """Cache the YOLO model so it is only loaded once per Streamlit process."""
    return load_model(DEFAULT_WEIGHTS)


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

st.title("🚶 Walking Paths Detector")
st.write(
    "Upload a video to detect and track people using **YOLOv12-nano + BoT-SORT**. "
    "The output video overlays **bounding boxes** and **coloured walking-path trails** "
    "for each tracked individual."
)

uploaded = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"],
    help="Supported formats: MP4, AVI, MOV, MKV",
)

if uploaded is not None:
    st.video(uploaded)   # preview the raw upload

    if st.button("▶ Run detection", type="primary"):
        # ------------------------------------------------------------------
        # Save the upload to a temp file so OpenCV / YOLO can open it
        # ------------------------------------------------------------------
        suffix = pathlib.Path(uploaded.name).suffix or ".mp4"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(uploaded.read())
            input_path = tmp_in.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_out:
            output_path = tmp_out.name

        # ------------------------------------------------------------------
        # Two-phase progress: detection then annotation
        # ------------------------------------------------------------------
        from pipeline import annotate_video, track_people

        here = pathlib.Path(__file__).parent
        tracker_path = str(here / DEFAULT_TRACKER)

        try:
            # Phase 1 — detection & tracking
            st.markdown("**Phase 1 of 2 — Detecting & tracking people…**")
            detect_bar = st.progress(0, text="Waiting for first frame…")

            def on_detect(frame_idx: int, total: int) -> None:
                pct = int(frame_idx / max(total, 1) * 100)
                detect_bar.progress(pct, text=f"Detecting — frame {frame_idx} / {total}")

            model   = get_model()
            results = track_people(model, input_path, tracker=tracker_path, progress=on_detect)
            detect_bar.progress(100, text="Detection complete ✓")

            # Phase 2 — drawing boxes + trails onto the original frames
            st.markdown("**Phase 2 of 2 — Annotating video…**")
            annotate_bar = st.progress(0, text="Waiting for first frame…")

            def on_annotate(frame_idx: int, total: int) -> None:
                pct = int(frame_idx / max(total, 1) * 100)
                annotate_bar.progress(pct, text=f"Annotating — frame {frame_idx} / {total}")

            annotate_video(
                input_path,
                output_path,
                results,
                conf=conf_threshold,
                progress=on_annotate,
            )
            annotate_bar.progress(100, text="Annotation complete ✓")

            st.success("Done!")

        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")
            st.stop()

        # ------------------------------------------------------------------
        # Results — preview + download
        # ------------------------------------------------------------------
        st.subheader("📹 Annotated output")

        output_bytes = pathlib.Path(output_path).read_bytes()

        # st.video works best with H.264; if the codec fell back to mp4v the
        # preview may not play in all browsers — the download always works.
        try:
            st.video(output_bytes)
        except Exception:
            st.info(
                "Inline preview unavailable (codec issue). "
                "Use the download button below."
            )

        st.download_button(
            label="⬇️ Download annotated video",
            data=output_bytes,
            file_name="walking_paths.mp4",
            mime="video/mp4",
        )
