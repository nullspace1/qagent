"""Strictly typed construction of dynamic Pydantic discriminated adapters."""

from collections.abc import Callable, Mapping
from inspect import getattr_static, isabstract
from typing import Annotated, Any, TypeVar, cast, get_args, get_type_hints

from pydantic import BaseModel, Discriminator, Tag, TypeAdapter

ModelT = TypeVar("ModelT", bound=BaseModel)


def literal_property_tag(model_type: type[ModelT], property_name: str) -> str:
    """Read a single string Literal from a discriminator property's return type."""
    descriptor = getattr_static(model_type, property_name)
    if not isinstance(descriptor, property) or descriptor.fget is None:
        raise TypeError(f"{model_type.__name__}.{property_name} must be a property")

    return_type = get_type_hints(descriptor.fget).get("return")
    literal_values = get_args(return_type)
    if len(literal_values) != 1 or not isinstance(literal_values[0], str):
        raise TypeError(
            f"{model_type.__name__}.{property_name} must return Literal['value']"
        )
    return literal_values[0]


def concrete_subclasses(base: type[ModelT]) -> tuple[type[ModelT], ...]:
    """Return every imported, concrete leaf subclass of a model base."""
    subclasses: list[type[ModelT]] = []
    for subclass in base.__subclasses__():
        descendants = concrete_subclasses(subclass)
        if descendants:
            subclasses.extend(descendants)
        elif not isabstract(subclass):
            subclasses.append(subclass)
    return tuple(subclasses)


def create_dynamic_adapter(
    base: type[ModelT],
    discriminator_name: str,
    tag_for: Callable[[type[ModelT]], str],
) -> TypeAdapter[ModelT]:
    """Build a callable-discriminator adapter from imported subclasses."""
    subclasses = concrete_subclasses(base)
    if not subclasses:
        raise TypeError(f"{base.__name__} has no concrete subclasses")

    def discriminator(value: Any) -> str | None:
        if isinstance(value, Mapping):
            mapping = cast(Mapping[object, object], value)
            candidate = mapping.get(discriminator_name)
        else:
            candidate: object = getattr(value, discriminator_name, None)
        return candidate if isinstance(candidate, str) else None

    tagged_subclasses: list[Any] = [
        Annotated[subclass, Tag(tag_for(subclass))]
        for subclass in subclasses
    ]
    union_schema: Any = tagged_subclasses[0]
    for tagged_subclass in tagged_subclasses[1:]:
        union_schema = union_schema | tagged_subclass
    schema: Any = Annotated[union_schema, Discriminator(discriminator)]
    return TypeAdapter(schema)
