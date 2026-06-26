"""
Walking Paths Detector — pipeline module
=========================================
Detects people in a video using YOLOv12-nano, tracks them with BoT-SORT,
and produces an annotated output video that shows:
  • bounding boxes with track-ID labels
  • colored walking-path trails (bottom-centre of each box over time)

Typical usage
-------------
As a library:
    from pipeline import run_pipeline
    run_pipeline("input.mp4", "output.mp4")

From the command line:
    python pipeline.py --input input.mp4 --output output.mp4
"""

import argparse
import pathlib
from collections import defaultdict
from typing import Callable, Optional

import cv2
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS = "yolo12n.pt"       # YOLOv12-nano checkpoint
DEFAULT_TRACKER = "botsort.yaml"     # BoT-SORT config (lives next to this file)
PERSON_CLASS    = 0                  # COCO class index for "person"
DEFAULT_CONF    = 0.5                # minimum detection confidence to draw

# BGR colour palette — one colour per track, cycling by track_id % len(COLORS)
COLORS = [
    (0,   255,   0),   # green
    (255,   0,   0),   # blue
    (0,     0, 255),   # red
    (0,   255, 255),   # yellow
    (255,   0, 255),   # magenta
    (255, 165,   0),   # orange
]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(weights: str = DEFAULT_WEIGHTS) -> YOLO:
    """Load and return a YOLO model from *weights*.

    Parameters
    ----------
    weights:
        Path to the ``.pt`` model file.

    Returns
    -------
    YOLO
        Loaded YOLO model ready for inference.
    """
    return YOLO(weights)


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------

def track_people(
    model: YOLO,
    video_path: str,
    tracker: str = DEFAULT_TRACKER,
    progress: Optional[Callable[[int, int], None]] = None,
) -> list:
    """Run YOLO tracking on *video_path* and return per-frame results.

    Parameters
    ----------
    model:
        A loaded YOLO model (see :func:`load_model`).
    video_path:
        Path to the input video file.
    tracker:
        Path to the tracker config YAML (e.g. ``botsort.yaml``).
    progress:
        Optional callback ``(frame_idx, total_frames)`` fired after each
        detected frame — use this to drive a progress bar.

    Returns
    -------
    list[ultralytics.engine.results.Results]
        One entry per frame, each containing detected boxes with track IDs.
    """
    # Read total frame count up front so the progress callback can show %.
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # stream=True returns a generator (one Result per frame) so we can
    # report progress incrementally instead of blocking until the end.
    stream = model.track(
        source=video_path,
        tracker=tracker,
        save=False,    # we render the output ourselves
        show=False,    # headless — no pop-up window
        stream=True,
    )

    results = []
    for frame_idx, result in enumerate(stream):
        results.append(result)
        if progress is not None:
            progress(frame_idx + 1, total)
    return results


# ---------------------------------------------------------------------------
# Geometry helper
# ---------------------------------------------------------------------------

def _bottom_center(xyxy: list) -> tuple[int, int]:
    """Return the bottom-centre pixel of a bounding box.

    Parameters
    ----------
    xyxy:
        Bounding box as ``[x1, y1, x2, y2]`` (float or int).

    Returns
    -------
    tuple[int, int]
        ``(cx, y2)`` — horizontal centre, bottom edge.
    """
    x1, _y1, x2, y2 = xyxy
    return (int((x1 + x2) / 2), int(y2))


# ---------------------------------------------------------------------------
# Video annotation
# ---------------------------------------------------------------------------

def annotate_video(
    video_path: str,
    output_path: str,
    results: list,
    conf: float = DEFAULT_CONF,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Overlay bounding boxes and walking-path trails on *video_path*.

    For every frame the function:
    1. Draws the YOLO bounding box and ``ID:<n>`` label for each tracked person.
    2. Appends the person's bottom-centre coordinate to their trail history.
    3. Draws the full accumulated trail as a polyline in that person's colour.

    Parameters
    ----------
    video_path:
        Path to the **original** input video (used as the drawing canvas).
    output_path:
        Where to save the annotated video (``*.mp4`` recommended).
    results:
        Per-frame tracking results from :func:`track_people`.
    conf:
        Minimum confidence threshold; detections below this are ignored.
    progress:
        Optional callback ``(frame_idx, total_frames)`` called after each
        frame — useful for driving a progress bar in the UI.

    Returns
    -------
    str
        The resolved *output_path* (same value as the argument).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Try H.264 first (plays inline in browsers / Streamlit); fall back to MP4V
    writer = _open_writer(output_path, fps, width, height)

    # trail_history[track_id] = list of (cx, y2) bottom-centre points
    trail_history: dict[int, list[tuple[int, int]]] = defaultdict(list)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_idx >= len(results):
            break

        result = results[frame_idx]
        boxes  = result.boxes

        if boxes is not None:
            for box in boxes:
                cls  = int(box.cls[0].item())
                conf_score = box.conf[0].item()

                # Only annotate people above the confidence threshold
                if cls != PERSON_CLASS or conf_score < conf:
                    continue

                track_id = int(box.id[0]) if box.id is not None else -1
                coords   = box.xyxy[0].tolist()   # [x1, y1, x2, y2]
                color    = COLORS[track_id % len(COLORS)]

                # --- Bounding box + label ---
                x1, y1, x2, y2 = map(int, coords)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{track_id} {conf_score:.2f}"
                cv2.putText(
                    frame, label,
                    (x1, y1 - 6),              # just above the top-left corner
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2,
                    cv2.LINE_AA,
                )

                # --- Walking-path trail ---
                pt = _bottom_center(coords)
                trail_history[track_id].append(pt)

                if len(trail_history[track_id]) >= 2:
                    # Draw the entire accumulated trail as one polyline
                    pts_array = _trail_to_array(trail_history[track_id])
                    cv2.polylines(
                        frame,
                        [pts_array],
                        isClosed=False,
                        color=color,
                        thickness=2,
                        lineType=cv2.LINE_AA,
                    )

        writer.write(frame)
        frame_idx += 1

        # Fire the optional progress callback (e.g. Streamlit progress bar)
        if progress is not None:
            progress(frame_idx, total)

    cap.release()
    writer.release()
    return output_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _open_writer(
    output_path: str,
    fps: int,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """Create a VideoWriter, preferring H.264 and falling back to MP4V.

    H.264 (avc1) plays inline in browsers and Streamlit's ``st.video``.
    If the codec is unavailable (common on some Windows builds) we fall
    back to the more universally available MP4V codec.
    """
    for fourcc_code in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer

    raise RuntimeError(
        f"Could not create VideoWriter for {output_path}. "
        "Make sure OpenCV was built with video-write support."
    )


def _trail_to_array(trail: list[tuple[int, int]]):
    """Convert a list of (x, y) points to the shape cv2.polylines expects."""
    import numpy as np
    return np.array(trail, dtype="int32").reshape(-1, 1, 2)


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    input_path: str,
    output_path: str = "output.mp4",
    weights: str = DEFAULT_WEIGHTS,
    tracker: str = DEFAULT_TRACKER,
    conf: float = DEFAULT_CONF,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Run the full detection → tracking → annotation pipeline.

    Parameters
    ----------
    input_path:
        Path to the source video.
    output_path:
        Destination for the annotated video.
    weights:
        Path to the YOLO model weights file.
    tracker:
        Path to the BoT-SORT (or ByteTrack) YAML config.
    conf:
        Minimum confidence for a detection to be drawn.
    progress:
        Optional ``(frame_idx, total)`` callback for progress reporting.

    Returns
    -------
    str
        Absolute path to the saved output video.
    """
    # Resolve the tracker path relative to this file's directory so the
    # module works regardless of the current working directory.
    here = pathlib.Path(__file__).parent
    if not pathlib.Path(tracker).is_absolute():
        tracker = str(here / tracker)

    print(f"[pipeline] Loading model: {weights}")
    model = load_model(weights)

    print(f"[pipeline] Tracking people in: {input_path}")
    results = track_people(model, input_path, tracker, progress=progress)

    print(f"[pipeline] Annotating video → {output_path}")
    annotate_video(input_path, output_path, results, conf=conf, progress=progress)

    output_abs = str(pathlib.Path(output_path).resolve())
    print(f"[pipeline] Done. Saved: {output_abs}")
    return output_abs


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Detect and track people, then draw walking-path trails."
    )
    parser.add_argument(
        "--input",  "-i",
        required=True,
        help="Path to the input video (mp4, avi, mov, …)",
    )
    parser.add_argument(
        "--output", "-o",
        default="output.mp4",
        help="Where to save the annotated video (default: output.mp4)",
    )
    parser.add_argument(
        "--weights", "-w",
        default=DEFAULT_WEIGHTS,
        help=f"YOLO model weights file (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--tracker", "-t",
        default=DEFAULT_TRACKER,
        help=f"Tracker config YAML (default: {DEFAULT_TRACKER})",
    )
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=DEFAULT_CONF,
        help=f"Minimum detection confidence 0–1 (default: {DEFAULT_CONF})",
    )

    args = parser.parse_args()

    saved = run_pipeline(
        input_path=args.input,
        output_path=args.output,
        weights=args.weights,
        tracker=args.tracker,
        conf=args.conf,
    )
    print(f"Output saved to: {saved}")
