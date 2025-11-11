#!/usr/bin/env bash
set -euo pipefail
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
python -m pip install --upgrade pip wheel
pip install -e .
pip install -q pytest
python scripts/dev_env_check.py
pytest -q
uvicorn vision.api.server:app --port 8000 --log-level warning &
API_PID=$!
sleep 2
curl -fsS http://127.0.0.1:8000/zones | head -c 200; echo
cp configs/zones.json configs/zones.json.bak
curl -fsS -X POST http://127.0.0.1:8000/zones -H 'Content-Type: application/json' -d '[{"name":"TestZone","points":[[10,10],[100,10],[100,100],[10,100]]}]' >/dev/null
curl -fsS http://127.0.0.1:8000/zones | head -c 200; echo
mv configs/zones.json.bak configs/zones.json
curl -fsS http://127.0.0.1:8000/rules | head -c 200; echo
kill $API_PID || true
sleep 1
python - <<'PY'
import numpy as np
from vision.detector.yolo import YOLODetector
from vision.tracker.core import IoUTracker
frame = np.zeros((480,640,3), dtype=np.uint8)
det = YOLODetector(model_pt="yolo11n.pt", imgsz=640)
_ = det(frame)
trk = IoUTracker(iou_thresh=0.4, max_age=5, min_hits=1)
t1 = trk.update([{"bbox":[100,100,160,200],"cls":"person","conf":0.9}])
t2 = trk.update([{"bbox":[105,102,165,202],"cls":"person","conf":0.9}])
assert len(t1)==1 and len(t2)==1 and t1[0]['id']==t2[0]['id']
print("detector_tracker_ok")
PY
python - <<'PY'
from vision.pipeline.main import run
print("pipeline_import_ok")
PY
