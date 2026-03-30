from pydantic import BaseModel, Field
from typing import Any
import uuid

class ToolCallRequest(BaseModel):
    tool:  str
    input: dict[str, Any] = Field(default_factory=dict)


class MCPContent(BaseModel):
    type: str = "text"
    text: str


class MCPResponse(BaseModel):
    content:  list[MCPContent]
    isError:  bool = False
    trace_id: str  = Field(default_factory=lambda: str(uuid.uuid4()))