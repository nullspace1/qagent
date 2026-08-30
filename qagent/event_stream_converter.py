"""Compatibility alias for the former event-stream converter module."""

from .model_message_converter import ModelMessageConverter

EventStreamConverter = ModelMessageConverter

__all__ = ["EventStreamConverter", "ModelMessageConverter"]
