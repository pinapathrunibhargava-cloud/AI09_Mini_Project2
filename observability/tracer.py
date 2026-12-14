"""Full 8-stage observability tracer (OpenTelemetry local + optional Langfuse SDK)."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from dotenv import load_dotenv
from opentelemetry.trace import Status, StatusCode

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.utilities.tracing import OTelTraceRecorder  # noqa: E402

try:
    from langfuse import Langfuse
except ImportError:  # pragma: no cover
    Langfuse = None  # type: ignore[assignment]


class HelpdeskTracer:
    """Instruments all 8 helpdesk agent spans with OpenTelemetry and optional Langfuse."""

    PLACEHOLDER_VALUES = {
        "",
        "your_langfuse_public_key_here",
        "your_langfuse_secret_key_here",
        "changeme",
        "none",
    }

    def __init__(self, env_path: Optional[Path] = None, force_local: bool = False) -> None:
        load_dotenv(dotenv_path=env_path or (PROJECT_ROOT / ".env"), override=False)
        self.recorder = OTelTraceRecorder(service_name="activity-05-helpdesk-agent")
        self.public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        self.secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        self.base_url = (
            os.getenv("LANGFUSE_BASE_URL")
            or os.getenv("LANGFUSE_HOST")
            or "https://cloud.langfuse.com"
        ).strip()

        self.langfuse_client: Optional[Any] = None
        self.langfuse_verified: bool = False
        if not force_local and self.has_valid_langfuse_credentials and Langfuse is not None:
            try:
                self.langfuse_client = Langfuse(
                    public_key=self.public_key,
                    secret_key=self.secret_key,
                    host=self.base_url,
                )
                self.langfuse_verified = bool(self.langfuse_client.auth_check())
            except Exception:
                self.langfuse_client = None
                self.langfuse_verified = False

    @property
    def has_valid_langfuse_credentials(self) -> bool:
        return (
            bool(self.public_key)
            and bool(self.secret_key)
            and self.public_key.lower() not in self.PLACEHOLDER_VALUES
            and self.secret_key.lower() not in self.PLACEHOLDER_VALUES
        )

    @property
    def observability_mode(self) -> str:
        return "langfuse_and_local_otel" if self.langfuse_verified else "local_opentelemetry"

    @contextmanager
    def span(
        self,
        name: str,
        as_type: str = "span",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Any]:
        lf_ctx = (
            self.langfuse_client.start_as_current_observation(name=name, as_type=as_type)
            if self.langfuse_client is not None
            else nullcontext()
        )
        with lf_ctx:
            with self.recorder.start_span(name, attributes=attributes) as otel_span:
                yield otel_span

    @staticmethod
    def record_generation_outcome(
        span: Any,
        *,
        finish_reason: Optional[str],
        response_text: str,
        reasoning_tokens: Optional[int] = None,
        fallback_used: bool = False,
        error_message: Optional[str] = None,
    ) -> None:
        """Record LLM generation finish reason, emptiness, and error state on span."""
        is_empty = len((response_text or "").strip()) == 0
        span.set_attribute("llm.finish_reason", finish_reason or "unknown")
        span.set_attribute("response.empty", is_empty)
        span.set_attribute("response.length_chars", len((response_text or "").strip()))
        span.set_attribute("response.fallback_used", fallback_used)
        if reasoning_tokens is not None:
            span.set_attribute("llm.reasoning_tokens", reasoning_tokens)
        if finish_reason == "length":
            span.add_event("llm.truncated", {"finish_reason": "length"})
        if is_empty:
            span.add_event("llm.empty_response")
            span.set_status(Status(StatusCode.ERROR, error_message or "Empty LLM generation content"))
        elif error_message:
            span.set_status(Status(StatusCode.ERROR, error_message))

    @staticmethod
    def record_final_response(
        span: Any,
        *,
        response_text: str,
        tool_status: str,
        cache_hit: bool = False,
        fallback_used: bool = False,
    ) -> None:
        """Record final response length, emptiness, cache status, and span status."""
        cleaned = (response_text or "").strip()
        is_empty = len(cleaned) == 0
        span.set_attribute("response.length_chars", len(cleaned))
        span.set_attribute("response.empty", is_empty)
        span.set_attribute("tool.status", tool_status)
        span.set_attribute("cache.hit", cache_hit)
        span.set_attribute("response.fallback_used", fallback_used)
        if is_empty:
            span.set_status(Status(StatusCode.ERROR, "Empty final response returned by agent"))

    def flush(self) -> None:
        if self.langfuse_client is not None:
            self.langfuse_client.flush()
