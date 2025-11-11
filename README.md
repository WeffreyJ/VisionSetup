# Vision Single-Window Pipeline

Minimal OpenCV-based pipeline for interactive no-go zones, posture labels, and entry/exit alerts.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install -e .
pytest -q
```

Run on webcam:

```bash
vision live --config configs/default.yaml --source 0
```

Run on a video file:

```bash
vision live --config configs/default.yaml --source src/vision/data/sample_20s.mp4 --max-frames 0
```

### Controls

- `z`: toggle draw mode, click to add polygon points
- `s`: save polygon as new zone (normalized)
- `c`: clear in-progress polygon
- `h`: toggle HUD
- `q`: quit

Entry events append to `logs/alerts.jsonl` and save thumbnails to `media/thumbs`.
