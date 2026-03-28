from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    data_path: Path
    chroma_path: Path
    collection_name: str
    gemini_model: str
    retrieval_limit: int


def load_config(base_dir: str | Path | None = None) -> AppConfig:
    load_dotenv()
    root = Path(base_dir or Path.cwd()).resolve()
    default_data_path = root / "simplified_routine_csvs_realistic"
    configured_data_path = os.getenv("DATA_PATH", str(default_data_path))
    data_path = Path(configured_data_path)
    if not data_path.is_absolute():
        data_path = (root / data_path).resolve()

    return AppConfig(
        data_path=data_path,
        chroma_path=(root / ".chroma").resolve(),
        collection_name=os.getenv("CHROMA_COLLECTION", "routine_generator_index"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        retrieval_limit=int(os.getenv("RETRIEVAL_LIMIT", "6")),
    )
