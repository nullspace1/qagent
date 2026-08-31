# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from collections.abc import Generator
from typing import Any, Protocol

import pytest
from jsonschema.exceptions import SchemaError
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from pydantic import BaseModel, ValidationError
from pydantic.json_schema import JsonSchemaValue

from qagent.app import App
from qagent.listeners import BaseEventListener
from qagent.messages import UserMessage
from qagent.serializable_tool import BaseSerializableTool
from qagent.server_config import ServerSettings
from qagent.session import Session
from qagent.settings import RunSettings

from conftest import Dependencies, SerializableEchoTool


class UnexpectedDependencies(BaseModel):
    unexpected: str = "value"


EMPTY_SCHEMA: JsonSchemaValue = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}
TOKEN_SCHEMA: JsonSchemaValue = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {"token": {"type": "string"}},
    "required": ["token"],
    "additionalProperties": False,
}
TOKEN_PROPERTIES: JsonSchemaValue = {"token": {"type": "string"}}


class AppFactory(Protocol):
    def __call__(self, schema: dict[str, Any] | None = None) -> App: ...


@pytest.fixture
def app_factory(tmp_path: Path) -> Generator[AppFactory, None, None]:
    created: list[App] = []

    def factory(schema: dict[str, Any] | None = None) -> App:
        root = tmp_path / f"app-{len(created)}"
        app = App(root)
        if schema is not None:
            (root / "config" / "dependency_format.json").write_text(
                json.dumps(schema.get("properties", schema)), encoding="utf-8"
            )
            app.refresh()
        created.append(app)
        return app

    yield factory

    for app in created:
        app_path = str(app.app_folder)
        while app_path in sys.path:
            sys.path.remove(app_path)
        for task in list(app.background_tasks):
            task.cancel()


def test_startup_creates_only_expected_defaults(app_factory: AppFactory) -> None:
    app = app_factory()

    assert (app.app_folder / "sessions").is_dir()
    assert (app.app_folder / "dependencies" / "tools").is_dir()
    assert (app.app_folder / "dependencies" / "event_listeners").is_dir()
    assert (app.app_folder / "config" / "agent_settings.json").is_file()
    assert (app.app_folder / "config" / "run_settings.json").is_file()
    assert (app.app_folder / "config" / "dependency_format.json").is_file()
    assert (app.app_folder / "config" / "server_settings.json").is_file()
    assert app.server_settings == ServerSettings(port=5000, allowed_origins=[])
    assert json.loads((app.app_folder / "config" / "server_settings.json").read_text(encoding="utf-8")) == {"port": 5000, "allowed_origins":[]}
    assert app._agent_settings().agent_name == "Your Agent"
    assert app._run_settings() == RunSettings()
    assert app.get_required_dependencies() == EMPTY_SCHEMA
    assert json.loads(
        (app.app_folder / "config" / "dependency_format.json").read_text(
            encoding="utf-8"
        )
    ) == {}


def test_startup_preserves_existing_dependency_schema(tmp_path: Path) -> None:
    root = tmp_path / "existing"
    config = root / "config"
    config.mkdir(parents=True)
    schema_path = config / "dependency_format.json"
    schema_path.write_text(json.dumps(TOKEN_PROPERTIES), encoding="utf-8")

    app = App(root)

    assert app.dependency_format == {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": TOKEN_PROPERTIES,
        "additionalProperties": False,
    }
    assert json.loads(schema_path.read_text(encoding="utf-8")) == TOKEN_PROPERTIES
    sys.path.remove(str(root.resolve()))


def test_invalid_schema_breaks_startup(tmp_path: Path) -> None:
    root = tmp_path / "invalid-schema"
    config = root / "config"
    config.mkdir(parents=True)
    (config / "dependency_format.json").write_text(
        json.dumps({"type": "not-a-json-schema-type"}), encoding="utf-8"
    )

    with pytest.raises(SchemaError):
        App(root)

    sys.path.remove(str(root.resolve()))


def test_incompatible_loaded_tool_breaks_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Scanner:
        def scan_instances(self, path: Path, cls: type[Any]) -> list[Any]:
            if cls is BaseSerializableTool:
                return [
                    SerializableEchoTool(
                        required_context={"missing": {"type": "string"}}
                    )
                ]
            if cls is BaseEventListener:
                return []
            raise AssertionError(cls)

    monkeypatch.setattr("qagent.app.ClassScanner", Scanner)
    root = tmp_path / "invalid-tool"

    with pytest.raises(ValueError, match="undeclared"):
        App(root)

    sys.path.remove(str(root.resolve()))


def test_valid_session_is_created_and_persisted(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)

    created = app.create_session(Dependencies(token="valid"))

    assert isinstance(created, Session)
    assert app._get_session_path(created.id).is_file()
    assert created.id in app.session_ids
    assert created.id in app.valid_sessions
    assert app.session_cache[created.id] is created
    assert created.id not in app.invalid_sessions


@pytest.mark.asyncio
async def test_session_status_reports_lifecycle_states(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    assert app.get_session_state("missing") == "none"

    created = app.create_session(Dependencies(token="valid"))
    assert isinstance(created, Session)
    assert app.get_session_state(created.id) == "waiting"

    semaphore = app.valid_sessions[created.id]
    await semaphore.acquire()
    try:
        assert app.get_session_state(created.id) == "running"
    finally:
        semaphore.release()

    app._get_session_path(created.id).write_text("{broken", encoding="utf-8")
    app.session_cache.pop(created.id)
    result = await app.get_session(created.id)
    assert isinstance(result, ValidationError)
    assert app.get_session_state(created.id) == "error"


def test_invalid_new_dependencies_create_no_artifacts(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    before = set((app.app_folder / "sessions").iterdir())

    result = app.create_session(UnexpectedDependencies())

    assert isinstance(result, JsonSchemaValidationError)
    assert set((app.app_folder / "sessions").iterdir()) == before
    assert app.invalid_sessions == {}


@pytest.mark.asyncio
async def test_structurally_corrupt_session_is_marked_invalid(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    session_id = "corrupt"
    app._get_session_path(session_id).write_text("{broken", encoding="utf-8")
    app.session_ids.add(session_id)
    app.valid_sessions[session_id] = asyncio.Semaphore(1)

    result = await app.get_session(session_id)

    assert isinstance(result, ValidationError)
    assert app.invalid_sessions[session_id] is result


@pytest.mark.asyncio
async def test_dependency_invalid_session_is_marked_and_cannot_be_messaged(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies(token="valid"))
    assert isinstance(created, Session)
    raw = json.loads(app._get_session_path(created.id).read_text(encoding="utf-8"))
    raw["dependencies"] = {"unexpected": "value"}
    app._get_session_path(created.id).write_text(json.dumps(raw), encoding="utf-8")
    app.session_cache.pop(created.id)

    loaded = await app.get_session(created.id)
    sent = await app.send_message(created.id, "blocked")
    messages = app.get_session_messages(created.id)

    assert isinstance(loaded, JsonSchemaValidationError)
    assert sent is loaded or isinstance(sent, JsonSchemaValidationError)
    assert isinstance(messages, JsonSchemaValidationError)
    assert created.id in app.session_ids
    assert created.id not in app.valid_sessions
    assert created.id in app.invalid_sessions
    assert app.background_tasks == set()


@pytest.mark.asyncio
async def test_valid_rehydration_clears_previous_invalid_entry(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    app.invalid_sessions[created.id] = JsonSchemaValidationError("old")

    loaded = await app.get_session(created.id)

    assert isinstance(loaded, Session)
    assert created.id not in app.invalid_sessions


def test_refresh_marks_and_recovers_sessions_transactionally(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    incompatible = {
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
        "additionalProperties": False,
    }
    schema_path = app.app_folder / "config" / "dependency_format.json"
    schema_path.write_text(
        json.dumps(incompatible["properties"]), encoding="utf-8"
    )

    app.refresh()
    assert created.id in app.session_ids
    assert created.id not in app.valid_sessions
    assert created.id in app.invalid_sessions

    schema_path.write_text(json.dumps(TOKEN_PROPERTIES), encoding="utf-8")
    app.refresh()
    assert created.id in app.valid_sessions
    assert created.id not in app.invalid_sessions


def test_failed_refresh_keeps_previous_runtime_configuration(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    previous_schema = app.dependency_format
    previous_tools = app.tools
    schema_path = app.app_folder / "config" / "dependency_format.json"
    schema_path.write_text(json.dumps({"type": "not-a-type"}), encoding="utf-8")

    with pytest.raises(SchemaError):
        app.refresh()

    assert app.dependency_format is previous_schema
    assert app.tools is previous_tools


def test_tool_schema_validation_allows_optional_matching_property(
    app_factory: AppFactory,
) -> None:
    app = app_factory()
    app.dependency_format = {
        "type": "object",
        "properties": {"token": {"type": "string"}},
    }
    app.tools = [
        SerializableEchoTool(required_context={"token": {"type": "string"}})
    ]

    app.validate_tool_contexts()
    app.tools = [
        SerializableEchoTool(required_context={"token": {"type": "integer"}})
    ]
    with pytest.raises(ValueError, match="incompatible"):
        app.validate_tool_contexts()


def test_get_session_messages_boundaries(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)

    assert app.get_session_messages(created.id, 0) == ([], -1)
    assert app.get_session_messages(created.id, -1) == ([], -1)
    assert app.get_session_messages(created.id, 1) == ([], -1)


def test_startup_registers_existing_session_files(app_factory: AppFactory) -> None:
    first = app_factory(TOKEN_SCHEMA)
    created = first.create_session(Dependencies())
    assert isinstance(created, Session)

    second = App(first.app_folder)

    assert created.id in second.session_ids
    assert created.id in second.valid_sessions
    assert created.id in second.session_cache


def test_load_session_prefers_active_cached_copy(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    app._get_session_path(created.id).write_text("{broken", encoding="utf-8")

    loaded = app._load_session(created.id)

    assert loaded is created
    assert created.id not in app.invalid_sessions


def test_only_load_session_populates_session_cache(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    app.session_cache.pop(created.id)

    app._save_session(created)
    assert created.id not in app.session_cache

    loaded = app._load_session(created.id)
    assert isinstance(loaded, Session)
    assert app.session_cache[created.id] is loaded


def test_get_sessions_includes_valid_and_invalid_session_ids(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    valid = app.create_session(Dependencies())
    invalid = app.create_session(Dependencies())
    assert isinstance(valid, Session)
    assert isinstance(invalid, Session)
    app._get_session_path(invalid.id).write_text("{broken", encoding="utf-8")
    app.session_cache.pop(invalid.id)
    app._load_session(invalid.id)

    statuses = {status.session_id: status.state for status in app.get_sessions()}

    assert statuses == {valid.id: "waiting", invalid.id: "error"}


@pytest.mark.asyncio
async def test_delete_removes_valid_and_invalid_sessions(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    app.invalid_sessions[created.id] = JsonSchemaValidationError("invalid")
    app.valid_sessions.pop(created.id)

    result = await app.delete_session(created.id)

    assert result == "Success"
    assert not app._get_session_path(created.id).exists()
    assert created.id not in app.session_ids
    assert created.id not in app.valid_sessions
    assert created.id not in app.session_cache
    assert created.id not in app.invalid_sessions
    assert await app.delete_session(created.id) == "Session does not exist"


class BlockingAgent:
    def __init__(self, started: asyncio.Event, release: asyncio.Event):
        self.started = started
        self.release = release

    async def send_message(self, session: Session, message: str) -> None:
        self.started.set()
        await self.release.wait()


class CacheMutatingAgent:
    def __init__(self, started: asyncio.Event, release: asyncio.Event):
        self.started = started
        self.release = release

    async def send_message(self, session: Session, message: str) -> None:
        session.messages.append(UserMessage(user_message=message))
        self.started.set()
        await self.release.wait()


@pytest.mark.asyncio
async def test_active_run_mutates_cached_session_before_save(
    app_factory: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    started, release = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(app, "get_agent", lambda: CacheMutatingAgent(started, release))

    assert await app.send_message(created.id, "live") == "Success"
    await asyncio.wait_for(started.wait(), timeout=1)

    cached = app._load_session(created.id)
    assert cached is created
    assert isinstance(cached.messages[-1], UserMessage)
    assert cached.messages[-1].user_message == "live"

    release.set()
    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)


async def wait_for_background_tasks(app: App) -> None:
    while app.background_tasks:
        await asyncio.gather(*list(app.background_tasks), return_exceptions=True)


@pytest.mark.asyncio
async def test_message_holding_lock_completes_before_delete(
    app_factory: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    started, release = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(app, "get_agent", lambda: BlockingAgent(started, release))

    assert await app.send_message(created.id, "hello") == "Success"
    await asyncio.wait_for(started.wait(), timeout=1)
    deletion = asyncio.create_task(app.delete_session(created.id))
    await asyncio.sleep(0)
    assert not deletion.done()
    release.set()

    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)
    assert await asyncio.wait_for(deletion, timeout=1) == "Success"


@pytest.mark.asyncio
async def test_waiter_order_obeys_first_lock_wins(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    semaphore = app.valid_sessions[created.id]
    await semaphore.acquire()
    read = asyncio.create_task(app.get_session(created.id))
    await asyncio.sleep(0)
    deletion = asyncio.create_task(app.delete_session(created.id))
    semaphore.release()

    assert isinstance(await asyncio.wait_for(read, timeout=1), Session)
    assert await asyncio.wait_for(deletion, timeout=1) == "Success"


@pytest.mark.asyncio
async def test_delete_first_makes_waiting_read_report_missing(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    semaphore = app.valid_sessions[created.id]
    await semaphore.acquire()
    deletion = asyncio.create_task(app.delete_session(created.id))
    await asyncio.sleep(0)
    read = asyncio.create_task(app.get_session(created.id))
    semaphore.release()

    assert await asyncio.wait_for(deletion, timeout=1) == "Success"
    assert await asyncio.wait_for(read, timeout=1) == "Session does not exist"
    assert await app.send_message(created.id, "late") == "Session does not exist"


@pytest.mark.asyncio
async def test_file_removed_after_lookup_does_not_leak_lock(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    semaphore = app.valid_sessions[created.id]
    await semaphore.acquire()
    read = asyncio.create_task(app.get_session(created.id))
    await asyncio.sleep(0)
    app._get_session_path(created.id).unlink()
    semaphore.release()

    assert await asyncio.wait_for(read, timeout=1) == "Session does not exist"
    assert not semaphore.locked()


@pytest.mark.asyncio
async def test_concurrent_second_send_reports_active(
    app_factory: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    started, release = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(app, "get_agent", lambda: BlockingAgent(started, release))

    assert await app.send_message(created.id, "first") == "Success"
    await asyncio.wait_for(started.wait(), timeout=1)
    assert await app.send_message(created.id, "second") == "Session is in use"
    release.set()
    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)


@pytest.mark.asyncio
async def test_background_save_failure_releases_semaphore(
    app_factory: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)

    class ImmediateAgent:
        async def send_message(self, session: Session, message: str) -> None:
            return None

    monkeypatch.setattr(app, "get_agent", lambda: ImmediateAgent())

    def fail_save(session: Session) -> None:
        raise OSError("save failed")

    monkeypatch.setattr(app, "_save_session", fail_save)

    assert await app.send_message(created.id, "hello") == "Success"
    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)

    assert not app.valid_sessions[created.id].locked()


@pytest.mark.asyncio
async def test_send_load_failure_releases_semaphore(
    app_factory: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)

    def fail_load(session_id: str) -> Session:
        raise OSError("load failed")

    monkeypatch.setattr(app, "_load_session", fail_load)

    with pytest.raises(OSError, match="load failed"):
        await app.send_message(created.id, "hello")

    assert not app.valid_sessions[created.id].locked()
