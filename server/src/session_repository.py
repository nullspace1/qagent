import asyncio
import threading
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from pydantic import ValidationError
from pydantic.json_schema import JsonSchemaValue

from server.src.dto import SessionState
from server.src.messages_base import BaseMessage
from server.src.session import Session

type SessionActive = Literal["Session is in use"]
type SessionDoesNotExist = Literal["Session does not exist"]
type Scheduled = Literal["Scheduled"]
type SessionValidationError = ValidationError | JsonSchemaValidationError
type MutationResult = Scheduled | SessionDoesNotExist | SessionActive | SessionValidationError

@dataclass
class SessionEntry:
    data : Session | SessionValidationError
    claimed: bool = False
    task: asyncio.Task[None] | None = None

    @classmethod
    def from_session(cls, session: Session) -> "SessionEntry":
        return cls(data=session)

    @classmethod
    def from_error(cls, error: SessionValidationError) -> "SessionEntry":
        return cls(data=error)
    
    def is_error(self) -> bool:
        return isinstance(self.data, (ValidationError, JsonSchemaValidationError))
    
    def is_session(self) -> bool:
        return isinstance(self.data, Session)
    
    def as_session(self) -> Session:
        if not self.is_session():
            raise TypeError("SessionEntry does not contain a valid Session")
        return cast(Session, self.data)
    
    def as_error(self) -> SessionValidationError:
        if not self.is_error():
            raise TypeError("SessionEntry does not contain a valid SessionValidationError")
        return cast(SessionValidationError, self.data)


class SessionRepository:
    def __init__(self, session_path: Path, dependency_format: JsonSchemaValue):
        self.validate_dependency_format(dependency_format)
        self.session_path = session_path
        self.session_path.mkdir(parents=True, exist_ok=True)
        self.dependency_format = dependency_format
        self.active_sessions: dict[str, SessionEntry] = {}
        self.lock = threading.Lock()
        self._init_active_sessions()


    def session_ids(self) -> list[str]:
        return sorted(self.active_sessions)

    def save_session(self, session: Session) -> SessionValidationError | None:
        try:
            self._validate_schema(session)
        except (ValidationError, JsonSchemaValidationError) as error:
            return error

        self._save_into_file(session)
        current = self.active_sessions.get(session.id)
        if current is not None and current.claimed and current.data is session:
            current.data = session
        else:
            self.active_sessions[session.id] = SessionEntry.from_session(session)
        return None

    def read_session(self, session_id: str) -> Session | SessionValidationError | None:
        entry = self.active_sessions.get(session_id)
        if entry is None:
            return None
        if entry.is_error():
            return entry.as_error()
        return entry.as_session().model_copy(deep=True)
        

    def read_messages(
        self, session_id: str, index: int = 0
    ) -> tuple[list[BaseMessage], int] | SessionValidationError:
        session = self.read_session(session_id)
        if isinstance(session, (ValidationError, JsonSchemaValidationError)):
            return session
        if session is None:
            return [], -1
        if index < 0 or index > len(session.messages):
            return [], session.last_message_index()
        return session.messages[index:], session.last_message_index()

    def with_session(
        self,
        session_id: str,
        callback: Callable[[Session], Coroutine[Any, Any, None]],
    ) -> MutationResult:
        entry = self.active_sessions.get(session_id)
        if entry is None:
            return "Session does not exist"
        
        if entry.is_error():
            return entry.as_error()
        
        if not self._claim(entry):
            return "Session is in use"

        async def run() -> None:
            try:
                await callback(entry.as_session())
            finally:
                self.save_session(entry.as_session())

        try:
            self._schedule(session_id, entry, run())
        except BaseException:
            entry.claimed = False
            raise
        return "Scheduled"

    def delete_session(
        self, session_id: str
    ) -> Scheduled | SessionDoesNotExist | SessionActive:
        entry = self.active_sessions.get(session_id)
        if entry is None:
            return "Session does not exist"
        if not self._claim(entry):
            return "Session is in use"

        async def delete() -> None:
            path = self._session_path(session_id)
            if path.exists():
                path.unlink()
            with self.lock:
                if self.active_sessions.get(session_id) is entry:
                    del self.active_sessions[session_id]

        try:
            self._schedule(session_id, entry, delete())
        except BaseException:
            entry.claimed = False
            raise
        return "Scheduled"

    def get_session_state(
        self, session_id: str
    ) -> SessionState:
        entry = self.active_sessions.get(session_id)
        if entry is None:
            return "none"
        if entry.is_error():
            return "error"
        if entry.claimed:
            return "running"
        return "waiting"

    def refresh(self, dependency_format: JsonSchemaValue) -> None:
        self.validate_dependency_format(dependency_format)
        self.dependency_format = dependency_format
        disk_paths = {path.stem: path for path in self.session_path.glob("*.json")}
        for session_id, entry in list(self.active_sessions.items()):
            if entry.claimed:
                continue
            path = disk_paths.pop(session_id, None)
            if path is None:
                del self.active_sessions[session_id]
            else:
                self.active_sessions[session_id] = self._load_session(path)
        for session_id, path in disk_paths.items():
            self.active_sessions[session_id] = self._load_session(path)

    def update_idle_sessions(self, callback: Callable[[Session], None]) -> None:
        for entry in list(self.active_sessions.values()):
            if not self._claim(entry):
                continue
            try:
                callback(entry.as_session())
                self.save_session(entry.as_session())
            finally:
                entry.claimed = False

    @staticmethod
    def validate_dependency_format(dependency_format: JsonSchemaValue) -> None:
        Draft202012Validator.check_schema(dependency_format)
        
    def pending_tasks(self) -> set[asyncio.Task[None]]:
        tasks: set[asyncio.Task[None]] = set()
        for entry in self.active_sessions.values():
            if entry.task is not None:
                tasks.add(entry.task)
        return tasks

    def _claim(self, entry: SessionEntry) -> bool:
        with self.lock:
            if entry.claimed:
                return False
            entry.claimed = True
            return True

    def _schedule(
        self, session_id: str, entry: SessionEntry, coroutine: Coroutine[Any, Any, None]
    ) -> None:
        try:
            task = asyncio.create_task(coroutine)
        except BaseException:
            coroutine.close()
            raise
        entry.task = task

        def task_done(completed: asyncio.Task[None]) -> None:
            if not completed.cancelled():
                _ = completed.exception()
            with self.lock:
                entry.claimed = False
                if self.active_sessions.get(session_id) is entry:
                    entry.task = None

        task.add_done_callback(task_done)

    def _init_active_sessions(self) -> None:
        for path in self.session_path.glob("*.json"):
            self.active_sessions[path.stem] = self._load_session(path)

    def _load_session(self, path: Path) -> SessionEntry:
        try:
            session = Session.model_validate_json(path.read_text(encoding="utf-8"))
            self._validate_schema(session)
            return SessionEntry.from_session(session)
        except (ValidationError, JsonSchemaValidationError) as error:
            return SessionEntry.from_error(error)

    def _save_into_file(self, session: Session) -> None:
        self._session_path(session.id).write_text(
            session.model_dump_json(indent=2), encoding="utf-8"
        )

    def _session_path(self, session_id: str) -> Path:
        return self.session_path / f"{session_id}.json"

    def _validate_schema(self, session: Session) -> None:
        Draft202012Validator(self.dependency_format).validate( # pyright: ignore[reportUnknownMemberType]
            session.dependencies.model_dump(mode="json")
        )
