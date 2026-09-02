import json
import sys
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ValidationError
from pydantic.json_schema import JsonSchemaValue
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError

from server.src.dto import SessionState, SessionStatus
from server.src.listeners import BaseEventListener, EventListener
from server.src.messages_base import BaseMessage
from server.src.model_definition import ModelDefinition, ModelDefinitions
from server.src.model_message_converter import ModelMessageConverter
from server.src.qagent import QAgent
from server.src.scanner import ClassScanner
from server.src.serializable_tool import BaseSerializableTool, SerializableTool
from server.src.server_config import ServerSettings
from server.src.session import Session, SessionDependencies
from server.src.session_repository import SessionRepository
from server.src.settings import AgentSettings, RunSettings


type SessionActive = Literal["Session is in use"]
type SessionDoesNotExist = Literal["Session does not exist"]
type SessionExists = Literal["Session exists"]
type Success = Literal["Success"]
type Scheduled = Literal["Scheduled"]
type SessionValidationError = ValidationError | JsonSchemaValidationError
type SessionUserMessagePending = Literal["Session user message pending"]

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
    session_repository: SessionRepository
    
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
        self.session_repository = SessionRepository(
            self._get_session_folder(), self.dependency_format
        )
        self.event_listeners = self._fetch_event_listeners()
        self.tools = self._fetch_tools()
        self.validate_tool_contexts()
        
    def get_sessions_status(self) -> list[SessionStatus]:
        return [
            SessionStatus(session_id=session_id, state=self.get_session_state(session_id))
            for session_id in self.session_repository.session_ids()
        ]
        
    def get_sessions(self) -> list[Session]:
        sessions: list[Session] = []
        for session_id in self.session_repository.session_ids():
            session = self.session_repository.read_session(session_id)
            if session is not None and isinstance(session, Session):
                sessions.append(session)
        return sessions

    async def send_message(
        self, session_id: str, message: str
    ) -> Success | SessionDoesNotExist | SessionActive | SessionValidationError:
        
        async def async_send_message(session: Session) -> None:
            try:
                agent = self.get_agent()
                await agent.send_message(session, message)
            except Exception as error:
                session.push_general_error_message(error)
            finally:
                self.session_repository.save_session(session)

        result = self.session_repository.with_session(session_id, async_send_message)
        return "Success" if result == "Scheduled" else result
    
    async def resend_last_message(
        self, session_id: str
    ) -> Success | SessionDoesNotExist | SessionActive | SessionValidationError:
        
        async def async_resend_last_message(session: Session) -> None:
            try:
                agent = self.get_agent()
                await agent.resend_last_message(session)
            except Exception as error:
                session.push_general_error_message(error)
            finally:
                self.session_repository.save_session(session)

        result = self.session_repository.with_session(session_id, async_resend_last_message)
        return "Success" if result == "Scheduled" else result
    
    def create_session(
        self, dependencies: BaseModel
    ) -> Session | ValidationError | JsonSchemaValidationError:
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
            
        error = self.session_repository.save_session(new_session)
        if error is not None:
            return error
        return new_session

    async def delete_session(
        self, session_id: str
    ) -> Scheduled | SessionDoesNotExist | SessionActive:
        return self.session_repository.delete_session(session_id)
    
    def get_session(self, session_id: str) -> Session | SessionDoesNotExist | SessionValidationError:
        session = self.session_repository.read_session(session_id)
        return "Session does not exist" if session is None else session
         
    def session_exists(self, session_id: str) -> bool:
        return self.session_repository.get_session_state(session_id) != "none"
      
    def get_session_messages(self, session_id: str, index: int = 0) -> tuple[list[BaseMessage],int] | SessionValidationError:
        return self.session_repository.read_messages(session_id, index)

    def refresh(self) -> None:
        dependency_format = self._dependency_format()
        self.session_repository.validate_dependency_format(dependency_format)
        event_listeners = self._fetch_event_listeners()
        tools = self._fetch_tools()
        self._validate_tool_contexts(tools, dependency_format)
        self.dependency_format = dependency_format
        self.event_listeners = event_listeners
        self.tools = tools
        self.session_repository.refresh(dependency_format)

    def refresh_session_agent_settings(self) -> None:
        settings = self._agent_settings()

        def update(session: Session) -> None:
            session.agent_settings = settings

        self.session_repository.update_idle_sessions(update)

    def validate_tool_contexts(self) -> None:
        """Verify that every tool context is declared by the app schema."""
        self._validate_tool_contexts(self.tools, self.dependency_format)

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

        for tool in tools:
            for context_name, context_schema in tool.required_context.items():
                configured_schema = properties.get(context_name) # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType] # type: ignore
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
        
    def get_session_state(
        self, session_id: str
    ) -> SessionState:
        return self.session_repository.get_session_state(session_id)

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
        return dependency_format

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
