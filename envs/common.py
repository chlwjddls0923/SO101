"""공용 경로와 설정 로더."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    return yaml.safe_load(path.read_text())
