from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(data: dict[str, Any], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def safe_divide(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0