import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class FileWriter:
    """Create default files without replacing user-owned configuration."""

    def write_text_if_missing(self, path: Path, content: str) -> None:
        self._write_if_missing(path, content)

    def write_json_if_missing(self, path: Path, content: Any) -> None:
        self._write_if_missing(path, json.dumps(content, indent=2))

    def write_model_if_missing(self, path: Path, model: BaseModel) -> None:
        self._write_if_missing(path, model.model_dump_json(indent=2))

    def _write_if_missing(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(content, encoding="utf-8")
