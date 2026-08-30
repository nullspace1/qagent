import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType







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
