"""Run the shared implementation from this platform's uv environment."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(source))
    runpy.run_path(str(source / Path(__file__).name), run_name="__main__")
