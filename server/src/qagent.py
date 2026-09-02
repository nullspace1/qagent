"""High-level conversation runner."""

from safe_result import Err

from .messages import (
    AgentRunCompletedMessage,
    AgentRunErrorMessage,
    ForgetLastMessage,
    UserMessage,
)
from .messages_base import BaseMessage
from .model_message_converter import ModelMessageConverter
from .session import Session


class QAgent:
    """Run session agents and record complete model-message boundaries."""

    def __init__(
        self, model_message_converter: ModelMessageConverter
    ) -> None:
        self.model_message_converter = model_message_converter

    async def send_message(self, session: Session, message: str) -> None:
        """Submit a user message and record the resulting model history."""

        
        await self._agent_loop(session, UserMessage(user_message=message))

    
    async def resend_last_message(self, session: Session) -> None:
        
        await self._agent_loop(session, ForgetLastMessage())
    
    async def _agent_loop(self, session: Session, message: BaseMessage):
        
        push_result = session.push_message(message)

        if isinstance(push_result, Err):
            return
        
        try:
            pull_result = session.pull_agent()
        except Exception as error:
            session.push_pulling_agent_error_message(error)
            return
        
        if isinstance(pull_result, Err):
            return

        agent, state, run_settings = pull_result.value
        history = self.model_message_converter.to_model_history(
            state.context
        )
        skip_initial_request = True

        try:
            async with agent.iter(
                user_prompt=None,
                message_history=history,
                deps=session.dependencies,
                **run_settings.as_kwargs(),
            ) as agent_run:
                async for node in agent_run:
                    if agent.is_model_request_node(node):
                        if skip_initial_request:
                            skip_initial_request = False
                            continue
                        if not self._record_message(
                            session,
                            self.model_message_converter.to_message(node.request),
                        ):
                            return
                    elif agent.is_call_tools_node(node):
                        if not self._record_message(
                            session,
                            self.model_message_converter.to_message(
                                node.model_response
                            ),
                        ):
                            return

            self._record_message(session, AgentRunCompletedMessage())
        except Exception as error:
            self._record_message(session, AgentRunErrorMessage.from_exception(error))

    def _record_message(self, session: Session, message: BaseMessage) -> bool:
        """Push a message and immediately advance the session state."""
        push_result = session.push_message(message)
        state_result = session.pull_state()
        return push_result.is_ok() and state_result.is_ok()
