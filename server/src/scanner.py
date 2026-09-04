import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType
from typing import cast

import yaml
from pydantic.json_schema import JsonSchemaValue

from server.src.serializable_tool import (
    BaseSerializableTool,
    SerializableTool,
    SkillTool,
)


class ClassScanner:

    def scan_instances[T](self, path: Path, cls: type[T]) -> list[T]:
        """Import direct Python files and instantiate their concrete subclasses."""
        if not path.is_dir():
            return []

        instances: list[T] = []
        for module_path in sorted(path.glob("*.py")):
            if module_path.name == "__init__.py":
                continue
            module = self._load_module(module_path)
            candidates = (
                candidate
                for _, candidate in inspect.getmembers(module, inspect.isclass)
                if candidate.__module__ == module.__name__
                and candidate is not cls
                and issubclass(candidate, cls)
                and not inspect.isabstract(candidate)
            )
            instances.extend(candidate() for candidate in candidates)
        return instances

    def _load_module(self, path: Path) -> ModuleType:
        resolved_path = path.resolve()
        path_digest = hashlib.sha256(str(resolved_path).encode()).hexdigest()
        module_name = f"_qagent_plugin_{path_digest}"
        existing_module = sys.modules.get(module_name)
        if isinstance(existing_module, ModuleType):
            return existing_module
        spec = importlib.util.spec_from_file_location(module_name, resolved_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import plugin module from {resolved_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        return module


class SkillScanner:
    """Load direct child ``SKILL.md`` files as serializable tools."""

    def scan_skills(self, path: Path) -> list[SkillTool]:
        if not path.is_dir():
            return []

        skills: list[SkillTool] = []
        for skill_path in sorted(path.glob("*/SKILL.md")):
            skills.append(self._load_skill(skill_path))
        return skills

    def _load_skill(self, path: Path) -> SkillTool:
        content = path.read_text(encoding="utf-8")
        lines = content.splitlines()
        if not lines or lines[0].strip() != "---":
            raise ValueError(f"Skill file {path} must start with YAML frontmatter")

        closing_index = next(
            (
                index
                for index, line in enumerate(lines[1:], start=1)
                if line.strip() == "---"
            ),
            None,
        )
        if closing_index is None:
            raise ValueError(f"Skill file {path} has unterminated YAML frontmatter")

        try:
            metadata = yaml.safe_load("\n".join(lines[1:closing_index]))
        except yaml.YAMLError as error:
            raise ValueError(f"Skill file {path} has invalid YAML frontmatter") from error
        if not isinstance(metadata, dict):
            raise ValueError(f"Skill file {path} frontmatter must be a mapping")

        name = metadata.get("name") # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        description = metadata.get("description") # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Skill file {path} requires a non-empty string 'name'")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(
                f"Skill file {path} requires a non-empty string 'description'"
            )

        prompt = "\n".join(lines[closing_index + 1 :]).strip()
        if not prompt:
            raise ValueError(f"Skill file {path} requires a non-empty prompt body")

        return SkillTool(
            name=name.strip(),
            description=description.strip(),
            prompt=prompt,
            required_context={},
        )


class ToolScanner:
    """Discover every supported tool and validate its required context."""

    def __init__(
        self,
        class_scanner: ClassScanner | None = None,
        skill_scanner: SkillScanner | None = None,
    ) -> None:
        self.class_scanner = (
            class_scanner if class_scanner is not None else ClassScanner()
        )
        self.skill_scanner = (
            skill_scanner if skill_scanner is not None else SkillScanner()
        )

    def scan_tools(
        self, path: Path, dependency_format: JsonSchemaValue
    ) -> list[SerializableTool]:
        script_tools = self.class_scanner.scan_instances(path, BaseSerializableTool)
        skill_tools = self.skill_scanner.scan_skills(path)
        tools: list[SerializableTool] = [*script_tools, *skill_tools]
        self._validate_tool_contexts(tools, dependency_format)
        return tools

    def _validate_tool_contexts(
        self,
        tools: list[SerializableTool],
        dependency_format: JsonSchemaValue,
    ) -> None:
        if dependency_format.get("type") != "object":
            raise ValueError("Dependency format must describe a JSON object")
        properties = dependency_format.get("properties")
        if not isinstance(properties, dict):
            raise ValueError("Dependency format must define object properties")
        configured_properties = cast(dict[str, object], properties)

        for tool in tools:
            for context_name, context_schema in tool.required_context.items():
                configured_schema = configured_properties.get(context_name)
                if configured_schema is None:
                    raise ValueError(
                        f"Tool {tool.tool_type!r} requires undeclared dependency "
                        f"{context_name!r}"
                    )
                if configured_schema != context_schema:
                    raise ValueError(
                        f"Tool {tool.tool_type!r} has an incompatible schema for "
                        f"dependency {context_name!r}"
                    )
