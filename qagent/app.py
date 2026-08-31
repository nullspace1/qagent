import asyncio
import json
import sys
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ValidationError
from pydantic.json_schema import JsonSchemaValue
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError

from qagent.dto import SessionStatus
from qagent.listeners import BaseEventListener, EventListener
from qagent.messages_base import BaseMessage
from qagent.model_definition import ModelDefinition, ModelDefinitions
from qagent.model_message_converter import ModelMessageConverter
from qagent.qagent import QAgent
from qagent.scanner import ClassScanner
from qagent.serializable_tool import BaseSerializableTool, SerializableTool
from qagent.server_config import ServerSettings
from qagent.session import Session, SessionDependencies
from qagent.settings import AgentSettings, RunSettings


type SessionActive = Literal["Session is in use"]
type SessionDoesNotExist = Literal["Session does not exist"]
type SessionExists = Literal["Session exists"]
type Success = Literal["Success"]
type SessionValidationError = ValidationError | JsonSchemaValidationError

class App:
    
    __DEFAULT_AGENT_SETTINGS = AgentSettings(
            agent_name="Your Agent",
            agent_description="Your agent description",
            model_definitions=ModelDefinitions(
                models=[ModelDefinition(provider="Provider Name", name="Model Name")]
            ),
        )
    __DEFAULT_RUN_SETTINGS = RunSettings()
    __DEFAULT_SERVER_SETTINGS = ServerSettings(port=5000, allowed_origins=[])
    __DEFAULT_DEPENDENCY_FORMAT: JsonSchemaValue = {}
    
    app_folder: Path
    scanner: ClassScanner
    event_listeners: list[EventListener]
    tools: list[SerializableTool]
    server_settings: ServerSettings
    dependency_format: JsonSchemaValue
    session_ids: set[str]
    valid_sessions: dict[str, asyncio.Semaphore]
    session_cache: dict[str, Session]
    invalid_sessions: dict[str, SessionValidationError]
    background_tasks: set[asyncio.Task[None]]
    
    def __init__(
        self,
        app_folder: Path,
    ) -> None:
        self.app_folder = app_folder.resolve()
        app_import_path = str(self.app_folder)
        if app_import_path not in sys.path:
            sys.path.append(app_import_path)
        self.scanner = ClassScanner()
        self._initialize(
            self.__DEFAULT_AGENT_SETTINGS,
            self.__DEFAULT_RUN_SETTINGS,
            self.__DEFAULT_DEPENDENCY_FORMAT,
        )
        self.server_settings = self._server_settings()
        self.dependency_format = self._dependency_format()
        self.event_listeners = self._fetch_event_listeners()
        self.tools = self._fetch_tools()
        self.validate_tool_contexts()
        self.session_ids = set()
        self.valid_sessions = {}
        self.session_cache = {}
        self.invalid_sessions = {}
        self.background_tasks = set()
        self._register_existing_sessions()
        
    def get_sessions(self) -> list[SessionStatus]:
        return [
            SessionStatus(session_id=session_id, state=self.get_session_state(session_id))
            for session_id in sorted(self.session_ids)
        ]

    async def send_message(
        self, session_id: str, message: str
    ) -> Success | SessionDoesNotExist | SessionActive | SessionValidationError:
        
        async def async_send_message(
            semaphore: asyncio.Semaphore, session: Session, message: str
        ) -> None:
            try:
                agent = self.get_agent()
                await agent.send_message(session, message)
                self._save_session(session)
            finally:
                semaphore.release()
            
        semaphore = self.valid_sessions.get(session_id)
        if semaphore is None:
            if session_id not in self.session_ids or not self.session_exists(session_id):
                self._forget_session(session_id)
                return "Session does not exist"
            loaded = self._load_session(session_id)
            if isinstance(loaded, (ValidationError, JsonSchemaValidationError)):
                return loaded
            semaphore = self.valid_sessions[session_id]
        
        if semaphore.locked():
            return "Session is in use"
        
        await semaphore.acquire()

        if (
            self.valid_sessions.get(session_id) is not semaphore
            or not self.session_exists(session_id)
        ):
            if not self.session_exists(session_id):
                self._forget_session(session_id)
            semaphore.release()
            return "Session does not exist"

        try:
            session = self._load_session(session_id)
        except Exception:
            semaphore.release()
            raise
        if isinstance(session, (ValidationError, JsonSchemaValidationError)):
            semaphore.release()
            return session

        try:
            task = asyncio.create_task(async_send_message(semaphore, session, message))
        except Exception:
            semaphore.release()
            raise
        self._track_task(task)
        
        return "Success"
    
    def create_session(
        self, dependencies: BaseModel
    ) -> Session | ValidationError | JsonSchemaValidationError:
        try:
            Draft202012Validator(self.dependency_format).validate( # type: ignore
                dependencies.model_dump(mode="json")
            )
        except JsonSchemaValidationError as error:
            return error

        try:
            new_session = Session(
                dependencies=SessionDependencies.model_validate(
                    dependencies.model_dump()
                ),
                agent_settings=self._agent_settings(),
                run_settings=self._run_settings(),
                listeners=self.event_listeners,
                tools=self.tools,
            )
        except ValidationError as e:
            return e
            
        self._save_session(new_session)
        loaded_session = self._load_session(new_session.id)
        if isinstance(loaded_session, (ValidationError, JsonSchemaValidationError)):
            return loaded_session
        return loaded_session

    async def delete_session(self, session_id: str) -> Success | SessionDoesNotExist:
        if session_id not in self.session_ids:
            return "Session does not exist"

        semaphore = self.valid_sessions.get(session_id)
        if semaphore is None:
            if not self.session_exists(session_id):
                self._forget_session(session_id)
                return "Session does not exist"
            self._get_session_path(session_id).unlink()
            self._forget_session(session_id)
            return "Success"

        await semaphore.acquire()
        try:
            if (
                self.valid_sessions.get(session_id) is not semaphore
                or not self.session_exists(session_id)
            ):
                if not self.session_exists(session_id):
                    self._forget_session(session_id)
                return "Session does not exist"

            self._get_session_path(session_id).unlink()
            self._forget_session(session_id)
            return "Success"
        finally:
            semaphore.release()
    
    async def get_session(self, session_id: str) -> Session | SessionDoesNotExist | SessionValidationError:
        
        semaphore = self.valid_sessions.get(session_id)
        if semaphore is None:
            if session_id not in self.session_ids or not self.session_exists(session_id):
                self._forget_session(session_id)
                return "Session does not exist"
            loaded = self._load_session(session_id)
            if isinstance(loaded, (ValidationError, JsonSchemaValidationError)):
                return loaded
            semaphore = self.valid_sessions[session_id]
        
        await semaphore.acquire()
        try:
            if (
                self.valid_sessions.get(session_id) is not semaphore
                or not self.session_exists(session_id)
            ):
                if not self.session_exists(session_id):
                    self._forget_session(session_id)
                return "Session does not exist"
            return self._load_session(session_id)
        finally:
            semaphore.release()
         
    def session_exists(self, session_id: str) -> bool:
        return self._get_session_path(session_id).exists()
      
    
    def get_session_messages(self, session_id: str, index: int = 0) -> tuple[list[BaseMessage],int] | SessionValidationError:

        session = self._load_session(session_id)
        
        if isinstance(session, (ValidationError, JsonSchemaValidationError)):
            return session
            
        conversation = session.messages
        
        if index < 0 or index > len(conversation):
            return list[BaseMessage](), session.last_message_index() 
       
        return session.messages[index:], session.last_message_index()

    
    def refresh(self) -> None:
        dependency_format = self._dependency_format()
        event_listeners = self._fetch_event_listeners()
        tools = self._fetch_tools()
        self._validate_tool_contexts(tools, dependency_format)
        self.dependency_format = dependency_format
        self.event_listeners = event_listeners
        self.tools = tools
        self._revalidate_sessions()

    def validate_tool_contexts(self) -> None:
        """Verify that every tool context is declared by the app schema."""
        self._validate_tool_contexts(self.tools, self.dependency_format)

    def _validate_tool_contexts(
        self,
        tools: list[SerializableTool],
        dependency_format: JsonSchemaValue,
    ) -> None:
        Draft202012Validator.check_schema(dependency_format)
        if dependency_format.get("type") != "object":
            raise ValueError("Dependency format must describe a JSON object")
        properties = dependency_format.get("properties")
        if not isinstance(properties, dict):
            raise ValueError("Dependency format must define object properties")

        for tool in tools:
            for context_name, context_schema in tool.required_context.items():
                configured_schema = properties.get(context_name) # type: ignore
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

    def get_required_dependencies(self) -> JsonSchemaValue:
        return self.dependency_format.copy()
        
    def get_agent(self) -> QAgent:
        return QAgent(
            model_message_converter=ModelMessageConverter(),
        )
        
    def _load_session(self, session_id: str) -> Session | SessionValidationError:
        cached_session = self.session_cache.get(session_id)
        if cached_session is not None:
            self.invalid_sessions.pop(session_id, None)
            self.valid_sessions.setdefault(session_id, asyncio.Semaphore(1))
            return cached_session

        data = self._get_session_path(session_id).read_text(encoding="utf-8")
        try:
            session = Session.model_validate_json(data)
        except ValidationError as error:
            self.session_cache.pop(session_id, None)
            self.invalid_sessions[session_id] = error
            self.valid_sessions.pop(session_id, None)
            self.session_ids.add(session_id)
            return error

        try:
            raw_session_value: object = json.loads(data)
            if not isinstance(raw_session_value, dict):
                raise ValueError("Session data must be a JSON object")
            raw_session = cast(dict[str, object], raw_session_value)
            dependencies = raw_session.get("dependencies")
            Draft202012Validator(self.dependency_format).validate(  # type: ignore[reportUnknownMemberType]
                dependencies
            )
        except JsonSchemaValidationError as error:
            self.session_cache.pop(session_id, None)
            self.invalid_sessions[session_id] = error
            self.valid_sessions.pop(session_id, None)
            self.session_ids.add(session_id)
            return error

        self.invalid_sessions.pop(session_id, None)
        self.session_ids.add(session_id)
        self.valid_sessions.setdefault(session_id, asyncio.Semaphore(1))
        self.session_cache[session_id] = session
        return session
    
    def get_session_state(
        self, session_id: str
    ) -> Literal["running", "waiting", "error", "none"]:
        
        if session_id not in self.session_ids or not self.session_exists(session_id):
            return "none"
        
        if session_id in self.invalid_sessions:
            return "error"
        
        semaphore = self.valid_sessions.get(session_id)
        if semaphore is not None and semaphore.locked():
            return "running"
        
        return "waiting"

    def _register_existing_sessions(self) -> None:
        for session_path in self._get_session_folder().glob("*.json"):
            self.session_ids.add(session_path.stem)
            self._load_session(session_path.stem)

    def _revalidate_sessions(self) -> None:
        scanned_ids = {
            path.stem for path in self._get_session_folder().glob("*.json")
        }
        for stale_id in self.session_ids - scanned_ids:
            self._forget_session(stale_id)
        self.session_ids.update(scanned_ids)
        for session_id in scanned_ids:
            self.session_cache.pop(session_id, None)
            self._load_session(session_id)

    def _forget_session(self, session_id: str) -> None:
        """Remove a session ID and all of its validity bookkeeping."""
        self.session_ids.discard(session_id)
        self.valid_sessions.pop(session_id, None)
        self.session_cache.pop(session_id, None)
        self.invalid_sessions.pop(session_id, None)

    def _track_task(self, task: asyncio.Task[None]) -> None:
        self.background_tasks.add(task)

        def task_done(completed: asyncio.Task[None]) -> None:
            self.background_tasks.discard(completed)
            if not completed.cancelled():
                _ = completed.exception()

        task.add_done_callback(task_done)
        
    def _save_session(self, session: Session) -> None:
        with self._get_session_path(session.id).open("w", encoding="utf-8") as f:
            f.write(session.model_dump_json(indent=2))

    def _agent_settings(self) -> AgentSettings:
        with self._get_config_file("agent_settings").open() as f:
            return AgentSettings.model_validate_json(f.read())

    def _run_settings(self) -> RunSettings:
        with self._get_config_file("run_settings").open() as f:
            return RunSettings.model_validate_json(f.read())

    def _server_settings(self) -> ServerSettings:
        with self._get_config_file("server_settings").open() as f:
            return ServerSettings.model_validate_json(f.read())

    def _dependency_format(self) -> JsonSchemaValue:
        with self._get_config_file("dependency_format").open() as config_file:
            properties: object = json.load(config_file)
        if not isinstance(properties, dict):
            raise ValueError("Dependency format must be a JSON object")
        dependency_format: JsonSchemaValue = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": cast(JsonSchemaValue, properties),
            "additionalProperties": False,
        }
        Draft202012Validator.check_schema(dependency_format)  # type: ignore
        return dependency_format

    def _get_session_path(self, session_id: str) -> Path:
        return self._get_session_folder() / Path(session_id + ".json")

    def _get_session_folder(self) -> Path:
        return self.app_folder / "sessions"

    def _get_config_file(self, config_name: str) -> Path:
        return self.app_folder / "config" / Path(config_name + ".json")

    def _get_dependency_folder(self, dependency: str) -> Path:
        return self.app_folder / "dependencies" / Path(dependency)

    def _fetch_event_listeners(self) -> list[EventListener]:
        event_listeners_path = self._get_dependency_folder("event_listeners")
        return self.scanner.scan_instances(event_listeners_path, BaseEventListener)

    def _fetch_tools(self) -> list[SerializableTool]:
        tools_path = self._get_dependency_folder("tools")
        return self.scanner.scan_instances(tools_path, BaseSerializableTool)
    
    def _initialize(
        self,
        default_agent_settings: AgentSettings,
        default_run_settings: RunSettings,
        default_dependency_format: JsonSchemaValue,
    ) -> None:
        self._get_session_folder().mkdir(parents=True, exist_ok=True)
        self._get_dependency_folder("event_listeners").mkdir(
            parents=True, exist_ok=True
        )
        self._get_dependency_folder("tools").mkdir(parents=True, exist_ok=True)
        self._write_default_config("agent_settings", default_agent_settings)
        self._write_default_config("run_settings", default_run_settings)
        self._write_default_config("server_settings", self.__DEFAULT_SERVER_SETTINGS)
        self._write_default_json("dependency_format", default_dependency_format)

    def _write_default_config(
        self, config_name: str, default_config: BaseModel
    ) -> None:
        config_path = self._get_config_file(config_name)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        if not config_path.exists():
            config_path.write_text(
                default_config.model_dump_json(indent=2), encoding="utf-8"
            )

    def _write_default_json(
        self, config_name: str, default_config: JsonSchemaValue
    ) -> None:
        config_path = self._get_config_file(config_name)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        if not config_path.exists():
            config_path.write_text(
                json.dumps(default_config, indent=2), encoding="utf-8"
            )
