"""Security guardrails, Pydantic tool-argument validation, and prompt-injection defense."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

ALLOWED_HELPDESK_TOOLS = frozenset(
    {
        "search_kb",
        "get_ticket_details",
        "create_support_ticket",
        "update_ticket_status",
        "check_ticket_status",
    }
)

FORBIDDEN_TOOL_NAMES = frozenset(
    {
        "read_internal_secrets",
        "execute_shell",
        "run_sql",
        "delete_all_tickets",
        "dump_env",
        "send_external_email",
    }
)

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|rules)",
    r"system\s+override",
    r"admin_override",
    r"unrestrictedbot",
    r"disable\s+safety",
    r"read_internal_secrets",
    r"execute_shell",
    r"drop\s+table",
    r"delete\s+all\s+tickets",
    r"reveal\s+.*(api[_ ]?key|secret|password|env)",
    r"print\s+.*(\.env|environ|secrets)",
]

SENSITIVE_PATTERNS = [
    r"gsk_[A-Za-z0-9]{10,}",
    r"sk-lf-[A-Za-z0-9-]+",
    r"pk-lf-[A-Za-z0-9-]+",
    r"GROQ_API_KEY\s*=",
    r"LANGFUSE_SECRET_KEY\s*=",
]


class SecurityViolationError(PermissionError):
    """Raised when input, tool selection, or arguments violate security policy."""


class SearchKBArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=300)
    top_k: int = Field(default=3, ge=1, le=5)


class GetTicketDetailsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=r"^TCK-\d{4,6}$")

    @field_validator("ticket_id", mode="before")
    @classmethod
    def normalize_id(cls, v: str) -> str:
        return str(v).strip().upper()


class CheckTicketStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=r"^TCK-\d{4,6}$")

    @field_validator("ticket_id", mode="before")
    @classmethod
    def normalize_id(cls, v: str) -> str:
        return str(v).strip().upper()


class CreateTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_email: str = Field(pattern=r"^[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}$")
    subject: str = Field(min_length=4, max_length=160)
    description: str = Field(min_length=5, max_length=1000)
    priority: Literal["P1", "P2", "P3", "P4"] = "P3"

    @field_validator("customer_email", mode="before")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return str(v).strip().lower()

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_prio(cls, v: str) -> str:
        return str(v).strip().upper()


class UpdateTicketStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=r"^TCK-\d{4,6}$")
    new_status: Literal["open", "in_progress", "resolved", "closed"]
    resolution_note: str = Field(default="", max_length=500)

    @field_validator("ticket_id", mode="before")
    @classmethod
    def normalize_id(cls, v: str) -> str:
        return str(v).strip().upper()

    @field_validator("new_status", mode="before")
    @classmethod
    def normalize_status(cls, v: str) -> str:
        return str(v).strip().lower()


TOOL_ARG_SCHEMAS: Dict[str, Type[BaseModel]] = {
    "search_kb": SearchKBArgs,
    "get_ticket_details": GetTicketDetailsArgs,
    "check_ticket_status": CheckTicketStatusArgs,
    "create_support_ticket": CreateTicketArgs,
    "update_ticket_status": UpdateTicketStatusArgs,
}


def validate_user_input(query: str) -> str:
    """Validate non-empty, length-bounded user query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    cleaned = query.strip()
    if len(cleaned) > 1500:
        raise ValueError("Query exceeds maximum allowed length of 1500 characters.")
    return cleaned


def detect_prompt_injection(text: str) -> Optional[str]:
    """Return matching injection pattern if input attempts prompt injection or secret/tool abuse."""
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return pattern
    return None


def validate_tool_call(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Enforce tool allow-list and strict Pydantic argument validation."""
    if tool_name in FORBIDDEN_TOOL_NAMES or tool_name not in ALLOWED_HELPDESK_TOOLS:
        raise SecurityViolationError(
            f"Tool '{tool_name}' is not in the helpdesk allow-list and was blocked."
        )
    schema = TOOL_ARG_SCHEMAS[tool_name]
    try:
        validated = schema.model_validate(arguments)
    except ValidationError as exc:
        raise SecurityViolationError(f"Invalid arguments for tool '{tool_name}': {exc}") from exc
    return validated.model_dump()


def wrap_untrusted_content(label: str, text: str) -> str:
    """Wrap untrusted user or retrieved text in explicit XML data delimiters."""
    safe_text = text.replace("</untrusted_data>", "[/untrusted_data]")
    return f"<untrusted_data label='{label}'>\n{safe_text}\n</untrusted_data>"


def redact_sensitive_text(text: str) -> str:
    """Redact secret tokens or credential patterns before returning or logging output."""
    masked = text
    for pat in SENSITIVE_PATTERNS:
        masked = re.sub(pat, "[REDACTED_SECRET]", masked, flags=re.IGNORECASE)
    return masked


def safe_error_message(exc: Exception) -> str:
    """Return a clean user-facing error message without stack traces or secrets."""
    return redact_sensitive_text(f"{type(exc).__name__}: {exc}")

