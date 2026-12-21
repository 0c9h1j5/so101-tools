import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
MODELS_DIR = REPO_ROOT / "models"
DOCS_DIR = REPO_ROOT / "docs"
DEFAULT_YOLO_MODEL = MODELS_DIR / "yolo11n.pt"

def ensure_import_paths():
    for p in (str(REPO_ROOT), str(SRC_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
