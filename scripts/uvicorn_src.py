import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vision.api.server import app  # noqa: E402
# Run with: uvicorn scripts.uvicorn_src:app --reload --port 8000
