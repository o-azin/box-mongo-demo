"""Pytest configuration — anchors the workspace root on sys.path so
test modules can import top-level packages like `agents` directly."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
