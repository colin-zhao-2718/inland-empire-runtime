"""Tool Registry — allowlist enforcement, schema validation, and lookup."""

from __future__ import annotations

from inland_empire.tools.base import Tool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Tool '{name}' is not registered")
        return tool

    def validate_arguments(self, name: str, arguments: object) -> list[str]:
        """Validate planner-controlled arguments against a tool's JSON schema.

        The runtime intentionally supports the small JSON Schema subset used by
        registered tools, keeping validation deterministic and dependency-free.
        """
        tool = self.get(name)
        schema = tool.input_schema or {}
        if not isinstance(arguments, dict):
            return ["arguments must be an object"]

        errors: list[str] = []
        properties = schema.get("properties", {})
        for required in schema.get("required", []):
            if required not in arguments:
                errors.append(f"missing required property '{required}'")

        if schema.get("additionalProperties") is False:
            for key in arguments:
                if key not in properties:
                    errors.append(f"unexpected property '{key}'")

        for key, value in arguments.items():
            property_schema = properties.get(key)
            if not property_schema:
                continue
            errors.extend(_validate_value(key, value, property_schema))
        return errors

    def list_allowed(self, allowlist: list[str] | None = None) -> list[str]:
        if allowlist is None:
            return list(self._tools.keys())
        return [name for name in allowlist if name in self._tools]

    def __contains__(self, name: str) -> bool:
        return name in self._tools


def _validate_value(name: str, value: object, schema: dict) -> list[str]:
    errors: list[str] = []
    expected = schema.get("type")
    type_matches = {
        "string": isinstance(value, str),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
    }
    if expected in type_matches and not type_matches[expected]:
        return [f"property '{name}' must be {expected}"]

    if isinstance(value, list):
        max_items = schema.get("maxItems")
        if max_items is not None and len(value) > int(max_items):
            errors.append(f"property '{name}' exceeds maxItems={max_items}")
        item_schema = schema.get("items", {})
        for index, item in enumerate(value):
            errors.extend(_validate_value(f"{name}[{index}]", item, item_schema))
    return errors
