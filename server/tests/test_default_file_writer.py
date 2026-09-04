from pathlib import Path

from pydantic import BaseModel

from server.src.default_file_writer import FileWriter


class ExampleConfig(BaseModel):
    enabled: bool


def test_default_file_writer_creates_supported_file_types(tmp_path: Path) -> None:
    writer = FileWriter()
    text_path = tmp_path / "nested" / "prompt.txt"
    json_path = tmp_path / "config.json"
    model_path = tmp_path / "model.json"

    writer.write_text_if_missing(text_path, "prompt")
    writer.write_json_if_missing(json_path, {"enabled": True})
    writer.write_model_if_missing(model_path, ExampleConfig(enabled=True))

    assert text_path.read_text(encoding="utf-8") == "prompt"
    assert json_path.read_text(encoding="utf-8") == '{\n  "enabled": true\n}'
    assert model_path.read_text(encoding="utf-8") == '{\n  "enabled": true\n}'


def test_default_file_writer_preserves_existing_files(tmp_path: Path) -> None:
    path = tmp_path / "existing.json"
    path.write_text("user content", encoding="utf-8")

    FileWriter().write_json_if_missing(path, {"replacement": True})

    assert path.read_text(encoding="utf-8") == "user content"
