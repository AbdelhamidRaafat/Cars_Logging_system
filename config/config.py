
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input files
VIDEO_PATH = PROJECT_ROOT / "data" / "videos" / "test_video.mp4"
MODEL_PATH = PROJECT_ROOT / "models" / "license_plate_detector.pt"

# Output files
CAPTURES_DIR = PROJECT_ROOT / "data" / "captures"

OUTPUT_PLATE = CAPTURES_DIR / "plate.jpg"
OUTPUT_VIDEO = CAPTURES_DIR / "annotated_video.mp4"

# Monitoring area: (x1, y1, x2, y2)
MONITORING_AREA = (120, 600, 950, 800)

# Detection settings
CONFIDENCE_THRESHOLD = 0.40
