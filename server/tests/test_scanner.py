from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pytest

from server.src.scanner import ClassScanner, SkillScanner


class ScanBase(ABC):
    @abstractmethod
    def value(self) -> str:
        raise NotImplementedError


def write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_scanner_discovers_direct_concrete_classes_deterministically(tmp_path: Path) -> None:
    import_line = f"from {ScanBase.__module__} import ScanBase\n"
    write(
        tmp_path / "b.py",
        import_line
        + "class Zebra(ScanBase):\n    def value(self): return 'zebra'\n"
        + "class Alpha(ScanBase):\n    def value(self): return 'alpha'\n",
    )
    write(
        tmp_path / "a.py",
        "from abc import abstractmethod\n"
        + import_line
        + "class Abstract(ScanBase):\n"
        + "    @abstractmethod\n    def value(self): raise NotImplementedError\n"
        + "class Concrete(ScanBase):\n    def value(self): return 'concrete'\n"
        + "class Unrelated: pass\n",
    )
    write(tmp_path / "__init__.py", "raise RuntimeError('ignored')\n")
    nested = tmp_path / "nested"
    nested.mkdir()
    write(nested / "ignored.py", "raise RuntimeError('ignored')\n")

    instances = ClassScanner().scan_instances(tmp_path, ScanBase)

    assert [instance.value() for instance in instances] == [
        "concrete",
        "alpha",
        "zebra",
    ]


def test_scanner_returns_empty_for_missing_directory(tmp_path: Path) -> None:
    assert ClassScanner().scan_instances(tmp_path / "missing", ScanBase) == []


def test_scanner_propagates_constructor_errors(tmp_path: Path) -> None:
    write(
        tmp_path / "plugin.py",
        f"from {ScanBase.__module__} import ScanBase\n"
        "class NeedsArgument(ScanBase):\n"
        "    def __init__(self, value): self.stored = value\n"
        "    def value(self): return self.stored\n",
    )

    with pytest.raises(TypeError):
        ClassScanner().scan_instances(tmp_path, ScanBase)


def test_scanner_reuses_cached_module(tmp_path: Path) -> None:
    write(
        tmp_path / "plugin.py",
        f"from {ScanBase.__module__} import ScanBase\n"
        "class Plugin(ScanBase):\n    def value(self): return 'cached'\n",
    )
    scanner = ClassScanner()

    first = scanner.scan_instances(tmp_path, ScanBase)
    second = scanner.scan_instances(tmp_path, ScanBase)

    assert type(first[0]) is type(second[0])


def test_skill_scanner_discovers_direct_skills_deterministically(tmp_path: Path) -> None:
    alpha = tmp_path / "alpha"
    zeta = tmp_path / "zeta"
    alpha.mkdir()
    zeta.mkdir()
    write(
        zeta / "SKILL.md",
        "---\nname: zeta\ndescription: Last skill\n---\n\nDo zeta work.\n",
    )
    write(
        alpha / "SKILL.md",
        "---\nname: alpha\ndescription: First skill\n---\n\n# Instructions\n\nDo alpha work.\n",
    )
    write(tmp_path / "ignored.md", "not a skill")
    nested = alpha / "nested"
    nested.mkdir()
    write(
        nested / "SKILL.md",
        "---\nname: nested\ndescription: Too deeply nested\n---\nIgnored.\n",
    )

    skills = SkillScanner().scan_skills(tmp_path)

    assert [skill.name for skill in skills] == ["alpha", "zeta"]
    assert skills[0].description == "First skill"
    assert skills[0].prompt == "# Instructions\n\nDo alpha work."
    assert skills[0].required_context == {}


def test_skill_scanner_returns_empty_for_missing_directory(tmp_path: Path) -> None:
    assert SkillScanner().scan_skills(tmp_path / "missing") == []


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("No frontmatter", "must start"),
        ("---\nname: test\n", "unterminated"),
        ("---\nname: [\n---\nPrompt", "invalid YAML"),
        ("---\n- invalid\n---\nPrompt", "must be a mapping"),
        ("---\ndescription: Missing name\n---\nPrompt", "'name'"),
        ("---\nname: test\n---\nPrompt", "'description'"),
        ("---\nname: test\ndescription: Empty body\n---\n", "prompt body"),
    ],
)
def test_skill_scanner_rejects_malformed_skills(
    tmp_path: Path, content: str, message: str
) -> None:
    skill_folder = tmp_path / "skill"
    skill_folder.mkdir()
    write(skill_folder / "SKILL.md", content)

    with pytest.raises(ValueError, match=message):
        SkillScanner().scan_skills(tmp_path)
