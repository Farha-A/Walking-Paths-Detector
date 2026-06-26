# Walking Paths Detector

Detects and tracks people in a video using **YOLOv12-nano** and **BoT-SORT**, then draws coloured walking-path trails on each tracked individual.

## What it does

For every person detected, the output video shows:
- A bounding box with a track ID and confidence score
- A coloured trail connecting the bottom-centre of their bounding box over time

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Web app
```bash
streamlit run app.py
```
Upload a video, adjust the confidence threshold in the sidebar, click **Run detection**, then preview or download the annotated result.

### Command line
```bash
python pipeline.py --input input.mp4 --output output.mp4
```

| Flag | Default | Description |
|---|---|---|
| `--input` | *(required)* | Path to the source video |
| `--output` | `output.mp4` | Where to save the annotated video |
| `--weights` | `yolo12n.pt` | YOLO model weights |
| `--tracker` | `botsort.yaml` | Tracker config YAML |
| `--conf` | `0.5` | Minimum detection confidence (0–1) |

## Files

| File | Purpose |
|---|---|
| `pipeline.py` | Core detection + annotation logic; importable as a module |
| `app.py` | Streamlit web interface |
| `yolo12n.pt` | YOLOv12-nano model weights |
| `botsort.yaml` | BoT-SORT tracker configuration |
| `requirements.txt` | Python dependencies |
