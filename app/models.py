from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from typing import Any, Optional, Dict
from mcp.server.mcpserver.prompts import base

from app.utils.mcp_fields import (
    MISSING,
    binary_data,
    content_text,
    is_error,
    mime_type,
    read,
    resource_contents,
    structured_content,
)


class MCPRequest(BaseModel):
    action: str


class RunToolRequest(BaseModel):
    tool_name: str
    args: Optional[Dict] = None


class RunToolResultContent(BaseModel):
    text: str
    # Any JSON value: protocol 2026-07-28 no longer limits structured content to objects.
    structuredContent: Optional[Any]
    # Set for non-text items, so a client can tell a downloaded file from a
    # message and save a binary payload (base64 in ``data``) as it came.
    type: Optional[str] = None
    uri: Optional[str] = None
    mimeType: Optional[str] = None
    data: Optional[str] = None

    def __init__(self, resultEntry):
        item_type = read(resultEntry, "type", "type")
        source = resultEntry
        if item_type == "resource":
            source = resource_contents(resultEntry)
        data = binary_data(source)
        is_file = item_type in ("resource", "resource_link", "image", "audio")
        uri = read(source, "uri", "uri")
        mime = mime_type(source)
        super().__init__(
            text=content_text(resultEntry),
            structuredContent=structured_content(resultEntry),
            type=item_type if is_file else None,
            uri=str(uri) if is_file and uri else None,
            mimeType=mime if is_file else None,
            data=data if is_file and isinstance(data, str) else None,
        )


def error_finder(result):
    if is_error(result):
        return True
    if hasattr(result, "error") and result.error:
        return True
    if (
        hasattr(result, "content")
        and isinstance(result.content, list)
        and any(is_error(item) for item in result.content)
    ):
        return True
    return False


def content_resolver(result, isError):
    """The content blocks of a result, whether it is an SDK model, a bridge model or a dict."""
    error = read(result, "error", "error")
    if isError and error:
        return [RunToolResultContent({"text": error})]
    content = read(result, "content", "content")
    if isinstance(content, list):
        return [RunToolResultContent(item) for item in content]
    text = read(result, "text", "text", MISSING)
    if text is not MISSING:
        return [RunToolResultContent({"text": text})]
    if isError:
        return [RunToolResultContent({"text": "An error occurred"})]
    return []


class MessageContent(BaseModel):
    type: str
    text: str


class Message(BaseModel):
    role: str
    content: MessageContent


class RunPromptResult(BaseModel):
    isError: bool
    meta: Optional[str]
    description: Optional[str]
    messages: list[Message]

    def map_message(self, message: base.Message) -> Message:
        content = MessageContent(
            type=message.content.type if hasattr(message.content, "type") else "text",
            text=(
                message.content.text
                if hasattr(message.content, "text")
                else str(message.content)
            ),
        )
        return Message(
            role=message.role if hasattr(message, "role") else "unknown",
            content=content,
        )

    def __init__(self, result):
        try:
            super().__init__(
                isError=False,
                meta=result.meta if hasattr(result, "meta") else None,
                description=(
                    result.description if hasattr(result, "description") else None
                ),
                messages=(
                    map(self.map_message, result.messages)
                    if hasattr(result, "messages")
                    else []
                ),
            )
        except Exception as e:
            super().__init__(
                isError=True,
                meta=None,
                description=f"Error processing prompt result: {e}",
                messages=[],
            )


class RunToolsResult(BaseModel):
    isError: bool
    content: list[RunToolResultContent]
    structuredContent: Optional[Any]
    # Whether the called tool is marked read-only; for the bridge, never sent.
    _read_only: bool = PrivateAttr(default=False)
    # What the tool says to the client and not to the model.
    meta: Optional[dict[str, Any]] = Field(default=None, serialization_alias="_meta")

    @model_serializer(mode="wrap")
    def _omit_absent_meta(self, handler: SerializerFunctionWrapHandler) -> dict:
        fields = handler(self)
        return (
            fields
            if self.meta
            else {
                key: value
                for key, value in fields.items()
                if key not in ("meta", "_meta")
            }
        )

    def __init__(self, result, read_only: bool = False):
        isError = error_finder(result)
        content = content_resolver(result, isError)
        meta = read(result, "meta", "_meta")
        super().__init__(
            isError=isError,
            content=content,
            structuredContent=structured_content(result),
            meta=meta if isinstance(meta, dict) else None,
        )
        self._read_only = read_only

    @property
    def read_only(self) -> bool:
        return self._read_only
