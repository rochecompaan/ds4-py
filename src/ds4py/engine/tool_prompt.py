"""Generate model-family-native prompts from caller-owned tool definitions."""

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


@dataclass(frozen=True)
class ToolDefinition:
    """Caller-owned tool schema; names, descriptions, and parameters are untrusted."""

    name: str
    description: str
    parameters: Mapping[str, object]


@dataclass(frozen=True)
class ToolPromptSpan:
    """A template span with an explicit trusted-rendering boundary."""

    text: str
    rendered: bool


class ToolPromptGenerator:
    """Generate executable family examples and schemas without native calls."""

    def __init__(self, family: str) -> None:
        self.family = family

    def generate(self, definitions: Iterable[ToolDefinition]) -> str:
        """Return the full prompt text for ordered tool definitions."""
        return "".join(span.text for span in self.spans(definitions))

    def spans(self, definitions: Iterable[ToolDefinition]) -> list[ToolPromptSpan]:
        """Separate trusted template markup from plain serialized definitions."""
        payloads = [
            {
                "name": item.name,
                "description": item.description,
                "parameters": item.parameters,
            }
            for item in definitions
        ]
        if self.family == "hermes":
            schemas = [
                json.dumps(
                    {"type": "function", "function": {**payload, "strict": False}},
                    ensure_ascii=False,
                )
                for payload in payloads
            ]
            return self._hermes(schemas)
        schemas = [json.dumps(payload, ensure_ascii=False, separators=(",", ":")) for payload in payloads]
        if self.family == "mistral5":
            return self._mistral(schemas)
        if self.family in ("deepseek4", "deepseek41"):
            return self._deepseek(schemas, v41=self.family == "deepseek41")
        if self.family == "glm":
            return self._glm(schemas)
        if self.family == "qwen":
            return self._qwen(schemas)
        raise ValueError(f"unknown tool prompt family: {self.family}")

    @staticmethod
    def _schema_spans(
        schemas: Iterable[str],
        prefix: str,
        suffix: str,
        *,
        qwen: bool = False,
        separator: str = "\n",
    ) -> list[ToolPromptSpan]:
        spans = [ToolPromptSpan(prefix, True)]
        for index, schema in enumerate(schemas):
            if index:
                spans.append(ToolPromptSpan(separator, True))
            if qwen:
                spans.append(ToolPromptSpan('{"type":"function","function":', True))
            spans.append(ToolPromptSpan(schema, False))
            if qwen:
                spans.append(ToolPromptSpan("}", True))
        spans.append(ToolPromptSpan(suffix, True))
        return spans

    @classmethod
    def _mistral(cls, schemas: Iterable[str]) -> list[ToolPromptSpan]:
        spans = [ToolPromptSpan("[AVAILABLE_TOOLS]", True), ToolPromptSpan("[", False)]
        for index, schema in enumerate(schemas):
            if index:
                spans.append(ToolPromptSpan(",", False))
            spans.extend(
                (
                    ToolPromptSpan('{"type":"function","function":', False),
                    ToolPromptSpan(schema, False),
                    ToolPromptSpan("}", False),
                )
            )
        spans.extend((ToolPromptSpan("]", False), ToolPromptSpan("[/AVAILABLE_TOOLS]", True)))
        return spans

    @classmethod
    def _deepseek(cls, schemas: Iterable[str], *, v41: bool) -> list[ToolPromptSpan]:
        calls = " calls" if v41 else "tool_calls"
        invoke = " invoke" if v41 else "invoke"
        parameter = " parameter" if v41 else "parameter"
        closing = f"</｜DSML｜{parameter}>"
        escaped = "&lt;" + closing[1:]
        doubly_escaped = "&amp;lt;" + closing[1:]
        prefix = (
            "## Tools\n\n"
            "You have access to native DSML tools. Invoke tools by writing exactly this shape:\n\n"
            f"<｜DSML｜{calls}>\n"
            f'<｜DSML｜{invoke} name="$TOOL_NAME">\n'
            f'<｜DSML｜{parameter} name="$PARAMETER_NAME" string="true|false">'
            f"$PARAMETER_VALUE</｜DSML｜{parameter}>\n"
            f"</｜DSML｜{invoke}>\n"
            f"</｜DSML｜{calls}>\n\n"
            "Tool calls are not allowed inside <think></think>; finish thinking before emitting DSML.\n\n"
            'String parameters use raw text and string="true". Numbers and booleans use JSON text and '
            'string="false".\n\n'
            "Inside string values only, escape a literal closing parameter tag as "
            f"{escaped}. To write that escaped spelling literally, use {doubly_escaped}. "
            "Other HTML entities are unchanged.\n\n"
            "### Available Tool Schemas\n\n<tools>"
        )
        return cls._schema_spans(schemas, prefix, "</tools>\n")

    @classmethod
    def _glm(cls, schemas: Iterable[str]) -> list[ToolPromptSpan]:
        suffix = (
            "</tools>\n\n"
            "Call example:\n"
            "<tool_call>$TOOL_NAME<arg_key>$PARAMETER_NAME</arg_key><arg_value>$PARAMETER_VALUE</arg_value></tool_call>\n\n"
            "Escape literal </arg_value> as &lt;/arg_value>; write &lt;/arg_value> literally as "
            "&amp;lt;/arg_value>. Other entities stay unchanged.\n"
        )
        return cls._schema_spans(schemas, "# Tools\n\n<tools>", suffix)

    @staticmethod
    def _hermes(schemas: Iterable[str]) -> list[ToolPromptSpan]:
        spans = [
            ToolPromptSpan(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
                True,
            )
        ]
        for schema in schemas:
            spans.extend((ToolPromptSpan("\n", True), ToolPromptSpan(schema, False)))
        spans.append(
            ToolPromptSpan(
                "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>',
                True,
            )
        )
        return spans

    @classmethod
    def _qwen(cls, schemas: Iterable[str]) -> list[ToolPromptSpan]:
        suffix = (
            "</tools>\n\n"
            "Call example:\n"
            "<tool_call>\n<function=$TOOL_NAME>\n<parameter=$PARAMETER_NAME>\n$PARAMETER_VALUE\n</parameter>\n"
            "</function>\n</tool_call>\n\n"
            "Escape literal </parameter> as &lt;/parameter>; write &lt;/parameter> literally as "
            "&amp;lt;/parameter>. Other entities stay unchanged.\n"
        )
        return cls._schema_spans(schemas, "# Tools\n\n<tools>", suffix, qwen=True)
