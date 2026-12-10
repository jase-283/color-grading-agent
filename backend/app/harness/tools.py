from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.harness.types import ImageAttachment


@dataclass
class ToolOutput:
    """工具执行返回协议：支持纯文本/JSON 观察结果，以及可选挂载给下一轮 VLM 观察的多模态图片。"""

    content: str
    images: list[ImageAttachment]
    metadata: dict[str, Any]


ToolHandler = Callable[..., Awaitable[ToolOutput | dict[str, Any] | str]]


class ToolDefinition:
    def __init__(
        self,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        handler: ToolHandler,
    ) -> None:
        self.name = name
        self.description = description
        self.args_schema = args_schema
        self.handler = handler

    def to_openai_schema(self) -> dict[str, Any]:
        json_schema = self.args_schema.model_json_schema()
        # 清理顶层 title 减少冗余 Prompt Token
        json_schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": json_schema,
            },
        }

    async def invoke(self, raw_args: dict[str, Any]) -> ToolOutput:
        validated = self.args_schema.model_validate(raw_args)
        res = await self.handler(validated)
        if isinstance(res, ToolOutput):
            return res
        if isinstance(res, dict):
            return ToolOutput(content=json.dumps(res, ensure_ascii=False), images=[], metadata=res)
        return ToolOutput(content=str(res), images=[], metadata={})


class ToolRegistry:
    """自研轻量工具注册与执行引擎：带参数强校验与异常容错回传（工具报错转为 Observation 供大模型自愈）。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        handler: ToolHandler,
    ) -> None:
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            args_schema=args_schema,
            handler=handler,
        )

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        tool_def = self._tools.get(name)
        if tool_def is None:
            err = {"error": f"Unknown tool '{name}'. Available tools: {list(self._tools.keys())}"}
            return ToolOutput(content=json.dumps(err, ensure_ascii=False), images=[], metadata=err)
        try:
            return await tool_def.invoke(arguments)
        except Exception as exc:  # noqa: BLE001
            err = {"error": f"Tool '{name}' execution failed: {exc}"}
            return ToolOutput(content=json.dumps(err, ensure_ascii=False), images=[], metadata=err)
