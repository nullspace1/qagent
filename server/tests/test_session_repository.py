from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError

from server.src.app import App
from server.src.default_file_writer import FileWriter
from server.src.scanner import ClassScanner, ToolScanner
from server.src.session import Session, SessionDependencies


def make_app(path: Path) -> App:
    scanner = ClassScanner()
    return App(
        path,
        class_scanner=scanner,
        tool_scanner=ToolScanner(class_scanner=scanner),
        file_writer=FileWriter(),
    )


async def drain(repository) -> None:
    while repository.pending_tasks():
        await asyncio.gather(*list(repository.pending_tasks()), return_exceptions=True)


@pytest.mark.asyncio
async def test_read_returns_snapshot_while_session_is_mutating(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    created = app.create_session(SessionDependencies())
    assert isinstance(created, Session)
    repository = app.session_repository
    started = asyncio.Event()
    release = asyncio.Event()

    async def mutate(session: Session) -> None:
        session.agent_settings.agent_name = "mutating"
        started.set()
        await release.wait()

    assert repository.with_session(created.id, mutate) == "Scheduled"
    await started.wait()
    snapshot = repository.read_session(created.id)
    assert isinstance(snapshot, Session)
    assert snapshot is not repository.active_sessions[created.id].data
    snapshot.agent_settings.agent_name = "snapshot only"
    assert repository.active_sessions[created.id].as_session().agent_settings.agent_name == "mutating"  # type: ignore[union-attr]
    release.set()
    await drain(repository)


@pytest.mark.asyncio
async def test_overlapping_mutations_fail_fast(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    created = app.create_session(SessionDependencies())
    assert isinstance(created, Session)
    repository = app.session_repository
    started = asyncio.Event()
    release = asyncio.Event()

    async def block(_: Session) -> None:
        started.set()
        await release.wait()

    assert repository.with_session(created.id, block) == "Scheduled"
    await started.wait()
    assert repository.with_session(created.id, block) == "Session is in use"
    assert repository.delete_session(created.id) == "Session is in use"
    release.set()
    await drain(repository)


@pytest.mark.asyncio
async def test_delete_valid_and_invalid_sessions_is_scheduled(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    valid = app.create_session(SessionDependencies())
    assert isinstance(valid, Session)
    invalid_path = tmp_path / "sessions" / "invalid.json"
    invalid_path.write_text("{broken", encoding="utf-8")
    app.session_repository.refresh(app.dependency_format)

    assert app.session_repository.delete_session(valid.id) == "Scheduled"
    assert app.session_repository.delete_session("invalid") == "Scheduled"
    await drain(app.session_repository)

    assert app.session_repository.read_session(valid.id) is None
    assert app.session_repository.read_session("invalid") is None
    assert not invalid_path.exists()


@pytest.mark.asyncio
async def test_failed_callback_releases_claim_and_consumes_exception(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path)
    created = app.create_session(SessionDependencies())
    assert isinstance(created, Session)

    async def fail(_: Session) -> None:
        raise RuntimeError("callback failed")

    assert app.session_repository.with_session(created.id, fail) == "Scheduled"
    await drain(app.session_repository)

    assert app.get_session_state(created.id) == "waiting"
    assert app.session_repository.pending_tasks() == set()


@pytest.mark.asyncio
async def test_second_delete_reports_active(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    created = app.create_session(SessionDependencies())
    assert isinstance(created, Session)

    assert app.session_repository.delete_session(created.id) == "Scheduled"
    assert app.session_repository.delete_session(created.id) == "Session is in use"
    await drain(app.session_repository)


def test_refresh_revalidates_and_reconciles_disk(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    created = app.create_session(SessionDependencies())
    assert isinstance(created, Session)
    path = tmp_path / "sessions" / f"{created.id}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["dependencies"] = {"unexpected": True}
    path.write_text(json.dumps(raw), encoding="utf-8")

    app.session_repository.refresh(app.dependency_format)

    assert isinstance(
        app.session_repository.read_session(created.id), JsonSchemaValidationError
    )
    path.unlink()
    app.session_repository.refresh(app.dependency_format)
    assert app.session_repository.read_session(created.id) is None
