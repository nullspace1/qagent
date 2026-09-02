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
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from server.src.app import App
from server.src.listeners import BaseEventListener
from server.src.messages import (
    AgentRunCompletedMessage,
    ModelResponseMessage,
    UserMessage,
)
from server.src.model_definition import ModelDefinitions
from server.src.serializable_tool import BaseSerializableTool
from server.src.server_config import ServerSettings
from server.src.session import Session
from server.src.settings import RunSettings

from server.tests.conftest import Dependencies, SerializableEchoTool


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
        for task in list(app.session_repository.pending_tasks()):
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

    monkeypatch.setattr("server.src.app.ClassScanner", Scanner)
    root = tmp_path / "invalid-tool"

    with pytest.raises(ValueError, match="undeclared"):
        App(root)

    sys.path.remove(str(root.resolve()))


def test_valid_session_is_created_and_persisted(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)

    created = app.create_session(Dependencies(token="valid"))

    assert isinstance(created, Session)
    assert (app.session_repository.session_path / f"{created.id}.json").is_file()
    entry = app.session_repository.active_sessions[created.id]
    assert entry.data is created


@pytest.mark.asyncio
async def test_session_status_reports_lifecycle_states(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    assert app.get_session_state("missing") == "none"

    created = app.create_session(Dependencies(token="valid"))
    assert isinstance(created, Session)
    assert app.get_session_state(created.id) == "waiting"

    started, release = asyncio.Event(), asyncio.Event()

    async def block(_: Session) -> None:
        started.set()
        await release.wait()

    assert app.session_repository.with_session(created.id, block) == "Scheduled"
    await started.wait()
    assert app.get_session_state(created.id) == "running"
    release.set()
    await wait_for_background_tasks(app)

    (app.session_repository.session_path / f"{created.id}.json").write_text(
        "{broken", encoding="utf-8"
    )
    app.session_repository.refresh(app.dependency_format)
    result = app.get_session(created.id)
    assert isinstance(result, ValidationError)
    assert app.get_session_state(created.id) == "error"


def test_invalid_new_dependencies_create_no_artifacts(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    before = set((app.app_folder / "sessions").iterdir())

    result = app.create_session(UnexpectedDependencies())

    assert isinstance(result, JsonSchemaValidationError)
    assert set((app.app_folder / "sessions").iterdir()) == before
    assert app.session_repository.active_sessions == {}


@pytest.mark.asyncio
async def test_structurally_corrupt_session_is_marked_invalid(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    session_id = "corrupt"
    (app.session_repository.session_path / f"{session_id}.json").write_text(
        "{broken", encoding="utf-8"
    )
    app.session_repository.refresh(app.dependency_format)

    result = app.get_session(session_id)

    assert isinstance(result, ValidationError)
    assert app.session_repository.active_sessions[session_id].data is result


@pytest.mark.asyncio
async def test_dependency_invalid_session_is_marked_and_cannot_be_messaged(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies(token="valid"))
    assert isinstance(created, Session)
    path = app.session_repository.session_path / f"{created.id}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["dependencies"] = {"unexpected": "value"}
    path.write_text(json.dumps(raw), encoding="utf-8")
    app.session_repository.refresh(app.dependency_format)

    loaded = app.get_session(created.id)
    sent = await app.send_message(created.id, "blocked")
    messages = app.get_session_messages(created.id)

    assert isinstance(loaded, JsonSchemaValidationError)
    assert sent is loaded or isinstance(sent, JsonSchemaValidationError)
    assert isinstance(messages, JsonSchemaValidationError)
    entry = app.session_repository.active_sessions[created.id]
    assert entry.is_error()
    assert app.session_repository.pending_tasks() == set()


@pytest.mark.asyncio
async def test_valid_rehydration_clears_previous_invalid_entry(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    app.session_repository.active_sessions[created.id].data = (
        JsonSchemaValidationError("old")
    )

    app.session_repository.refresh(app.dependency_format)

    loaded = app.get_session(created.id)

    assert isinstance(loaded, Session)
    assert not app.session_repository.active_sessions[created.id].is_error()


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
    assert created.id in app.session_repository.active_sessions
    assert app.session_repository.get_session_state(created.id) == "error"

    schema_path.write_text(json.dumps(TOKEN_PROPERTIES), encoding="utf-8")
    app.refresh()
    assert app.session_repository.get_session_state(created.id) == "waiting"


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


def test_refresh_session_agent_settings_updates_and_persists_existing_sessions(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    original_settings = created.agent_settings
    refreshed_settings = original_settings.model_copy(
        update={
            "agent_name": "Refreshed Agent",
            "agent_description": "Settings loaded after session creation",
        },
        deep=True,
    )
    app._get_config_file("agent_settings").write_text(
        refreshed_settings.model_dump_json(indent=2),
        encoding="utf-8",
    )

    app.refresh_session_agent_settings()

    assert created.agent_settings == refreshed_settings
    assert created.agent_settings != original_settings

    app.session_repository.refresh(app.dependency_format)
    reloaded = app.session_repository.read_session(created.id)

    assert isinstance(reloaded, Session)
    assert reloaded.agent_settings == refreshed_settings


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

    assert created.id in second.session_repository.active_sessions
    assert second.session_repository.get_session_state(created.id) == "waiting"
    assert isinstance(second.session_repository.read_session(created.id), Session)


def test_load_session_prefers_active_cached_copy(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    path = app.session_repository.session_path / f"{created.id}.json"
    path.write_text("{broken", encoding="utf-8")

    loaded = app.session_repository.read_session(created.id)

    assert isinstance(loaded, Session)
    assert loaded is not created
    assert app.session_repository.get_session_state(created.id) == "waiting"


def test_explicit_refresh_reloads_session_cache(app_factory: AppFactory) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    created.agent_settings.agent_name = "persisted"
    app.session_repository.save_session(created)
    app.session_repository.refresh(app.dependency_format)
    loaded = app.session_repository.read_session(created.id)
    assert isinstance(loaded, Session)
    assert loaded.agent_settings.agent_name == "persisted"


def test_get_sessions_includes_valid_and_invalid_session_ids(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    valid = app.create_session(Dependencies())
    invalid = app.create_session(Dependencies())
    assert isinstance(valid, Session)
    assert isinstance(invalid, Session)
    (app.session_repository.session_path / f"{invalid.id}.json").write_text(
        "{broken", encoding="utf-8"
    )
    app.session_repository.refresh(app.dependency_format)

    statuses = {status.session_id: status.state for status in app.get_sessions_status()}

    assert statuses == {valid.id: "waiting", invalid.id: "error"}


@pytest.mark.asyncio
async def test_delete_removes_valid_and_invalid_sessions(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    path = app.session_repository.session_path / f"{created.id}.json"
    path.write_text("{broken", encoding="utf-8")
    app.session_repository.refresh(app.dependency_format)

    result = await app.delete_session(created.id)

    assert result == "Scheduled"
    await wait_for_background_tasks(app)
    assert not path.exists()
    assert created.id not in app.session_repository.active_sessions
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

    snapshot = app.get_session(created.id)
    assert isinstance(snapshot, Session)
    assert snapshot is not created
    assert isinstance(snapshot.messages[-1], UserMessage)
    assert snapshot.messages[-1].user_message == "live"

    release.set()
    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)


async def wait_for_background_tasks(app: App) -> None:
    while app.session_repository.pending_tasks():
        await asyncio.gather(
            *list(app.session_repository.pending_tasks()), return_exceptions=True
        )


@pytest.mark.asyncio
async def test_resend_last_message_removes_only_previous_response_from_agent_state(
    app_factory: AppFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)

    created.push_message(UserMessage(user_message="original question"))
    created.push_message(
        ModelResponseMessage(
            pydantic_message=ModelResponse(
                parts=[TextPart(content="original response")]
            )
        )
    )
    created.push_message(AgentRunCompletedMessage())
    created.pull_state()
    app.session_repository.save_session(created)

    def replacement_response(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="replacement response")])

    replacement_model = FunctionModel(replacement_response)
    monkeypatch.setattr(
        ModelDefinitions,
        "create_fallback_model",
        lambda _: replacement_model,
    )

    assert await app.resend_last_message(created.id) == "Success"
    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)

    session = app.get_session(created.id)
    assert isinstance(session, Session)
    context = session.agent_state[-1].context

    assert any(
        isinstance(message, UserMessage)
        and message.user_message == "original question"
        for message in context
    )
    assert not any(
        isinstance(message, ModelResponseMessage)
        and message.response == "original response"
        for message in context
    )
    assert any(
        isinstance(message, ModelResponseMessage)
        and message.response == "replacement response"
        for message in context
    )


@pytest.mark.asyncio
async def test_message_holding_claim_makes_delete_fail_fast(
    app_factory: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    started, release = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(app, "get_agent", lambda: BlockingAgent(started, release))

    assert await app.send_message(created.id, "hello") == "Success"
    await asyncio.wait_for(started.wait(), timeout=1)
    assert await app.delete_session(created.id) == "Session is in use"
    release.set()

    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)
    assert await app.delete_session(created.id) == "Scheduled"
    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)


@pytest.mark.asyncio
async def test_read_snapshot_does_not_conflict_with_active_mutation(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    started, release = asyncio.Event(), asyncio.Event()

    async def block(session: Session) -> None:
        session.agent_settings.agent_name = "active"
        started.set()
        await release.wait()

    assert app.session_repository.with_session(created.id, block) == "Scheduled"
    await started.wait()
    snapshot = app.get_session(created.id)
    assert isinstance(snapshot, Session)
    assert snapshot.agent_settings.agent_name == "active"
    release.set()
    await wait_for_background_tasks(app)


@pytest.mark.asyncio
async def test_scheduled_delete_removes_session(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    assert await app.delete_session(created.id) == "Scheduled"
    await wait_for_background_tasks(app)
    assert app.get_session(created.id) == "Session does not exist"
    assert await app.send_message(created.id, "late") == "Session does not exist"


@pytest.mark.asyncio
async def test_explicit_refresh_reconciles_removed_file(
    app_factory: AppFactory,
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)
    path = app.session_repository.session_path / f"{created.id}.json"
    path.unlink()
    assert isinstance(app.get_session(created.id), Session)
    app.session_repository.refresh(app.dependency_format)
    assert app.get_session(created.id) == "Session does not exist"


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
async def test_background_save_failure_releases_claim(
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

    monkeypatch.setattr(app.session_repository, "save_session", fail_save)

    assert await app.send_message(created.id, "hello") == "Success"
    await asyncio.wait_for(wait_for_background_tasks(app), timeout=1)

    assert app.get_session_state(created.id) == "waiting"


@pytest.mark.asyncio
async def test_scheduling_failure_releases_claim(
    app_factory: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = app_factory(TOKEN_SCHEMA)
    created = app.create_session(Dependencies())
    assert isinstance(created, Session)

    def fail_schedule(*args: object) -> None:
        raise OSError("schedule failed")

    monkeypatch.setattr(app.session_repository, "_schedule", fail_schedule)

    with pytest.raises(OSError, match="schedule failed"):
        await app.send_message(created.id, "hello")

    assert app.get_session_state(created.id) == "waiting"
