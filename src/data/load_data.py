from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.config import RAW_FILE_MONTH_MAP
from src.paths import RAW_DIR


def load_single_csv(filepath: Path, month_str: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["month"] = pd.to_datetime(month_str)
    df["source_file"] = filepath.name
    return df


def load_all_raw_csvs() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for filename, month_str in RAW_FILE_MONTH_MAP.items():
        filepath = RAW_DIR / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Missing raw file: {filepath}")
        frames.append(load_single_csv(filepath, month_str))

    combined = pd.concat(frames, ignore_index=True)
    return combined