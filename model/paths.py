"""Repository-local, replaceable fitted inputs and writeable compiled-kernel cache."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("MOKMETRICS_MODEL_DATA", ROOT / "data" / "model"))
NATIVE_CACHE = ROOT / "build" / "native"
NATIVE_CACHE.mkdir(parents=True, exist_ok=True)
