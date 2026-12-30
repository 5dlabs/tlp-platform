"""Async text & multimodal OpenAI Agents for SMS/MMS parsing, receipt OCR, photo annotation, and office workflows."""

from __future__ import annotations

import re
from typing import Any, Literal

from agents import (
    Agent,
    AsyncComputer,
    CodeInterpreterTool,
    ComputerTool,
    FileSearchTool,
    ImageGenerationTool,
    WebSearchTool,
)
from agents.decorators import tool
from agents.mcp import MCPServer

from tlp_core.models import (
    AnnotatedPhotoDraft,
    CustomerEmailDraft,
    ReceiptExpenseDraft,
    SmsParsedCrewUpdate,
)
from tlp_core.tools import TLPToolContext
from tlp_openai_sip.guardrails import (
    draft_only_tool_input_guardrail,
    prompt_injection_input_guardrail,
    scrub_sensitive_tool_output_guardrail,
    sensitive_leak_guardrail,
)

_JOB_REF_RE = re.compile(r"\b(TLP-\d+|\d{4}-\d{3})\b", re.IGNORECASE)
_HOURS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:hrs?|hours?|h)\b", re.IGNORECASE)


def extract_sms_crew_update(body: str) -> SmsParsedCrewUpdate:
    """Deterministic offline parser extracting job reference and hours from crew SMS text."""
    cleaned = body.strip()
    job_match = _JOB_REF_RE.search(cleaned)
    hours_match = _HOURS_RE.search(cleaned)

    job_ref = job_match.group(1).upper() if job_match else "SMS-UNASSIGNED"
    hours = float(hours_match.group(1)) if hours_match else None
    if hours is not None and hours > 24.0:
        hours = None

    return SmsParsedCrewUpdate(
        job_reference=job_ref,
        summary=cleaned[:1000] if cleaned else "empty",
        hours_reported=hours,
        needs_clarification=job_match is None,
    )


class IsolatedVMComputer(AsyncComputer):
    """Remote VM boundary for OpenAI ComputerTool (never executes on the webhook host)."""

    def __init__(self, vm_endpoint_url: str | None = None) -> None:
        self.vm_endpoint_url = (vm_endpoint_url or "").strip()

    def _require_vm(self) -> str:
        if not self.vm_endpoint_url:
            raise RuntimeError("ComputerTool requires an isolated remote VM endpoint")
        return self.vm_endpoint_url

    @property
    def environment(self) -> Literal["mac", "windows", "ubuntu", "browser"]:
        return "browser"

    @property
    def dimensions(self) -> tuple[int, int]:
        return (1280, 800)

    async def screenshot(self) -> str:
        self._require_vm()
        raise NotImplementedError("Remote VM screenshot bridge wired during Phase 4")

    async def click(self, x: int, y: int, button: Literal["left", "right", "wheel", "back", "forward"]) -> None:
        del x, y, button
        self._require_vm()
        raise NotImplementedError("Remote VM click bridge wired during Phase 4")

    async def double_click(self, x: int, y: int) -> None:
        del x, y
        self._require_vm()
        raise NotImplementedError("Remote VM double_click bridge wired during Phase 4")

    async def scroll(self, x: int, y: int, scroll_x: int, scroll_y: int) -> None:
        del x, y, scroll_x, scroll_y
        self._require_vm()
        raise NotImplementedError("Remote VM scroll bridge wired during Phase 4")

    async def type(self, text: str) -> None:
        del text
        self._require_vm()
        raise NotImplementedError("Remote VM type bridge wired during Phase 4")

    async def wait(self) -> None:
        self._require_vm()
        raise NotImplementedError("Remote VM wait bridge wired during Phase 4")

    async def move(self, x: int, y: int) -> None:
        del x, y
        self._require_vm()
        raise NotImplementedError("Remote VM move bridge wired during Phase 4")

    async def keypress(self, keys: list[str]) -> None:
        del keys
        self._require_vm()
        raise NotImplementedError("Remote VM keypress bridge wired during Phase 4")

    async def drag(self, path: list[tuple[int, int]]) -> None:
        del path
        self._require_vm()
        raise NotImplementedError("Remote VM drag bridge wired during Phase 4")


def build_sms_parser_agent(ctx: TLPToolContext) -> Agent[Any]:
    """Structured async agent parsing messy field-crew SMS texts into SmsParsedCrewUpdate."""
    del ctx
    return Agent(
        name="SmsCrewParserAgent",
        instructions=(
            "Extract the masonry job reference (e.g., TLP-1042 or 2027-001), concise work summary, "
            "optional hours reported, and optional materials note from a crew SMS. "
            "If the job reference is missing or ambiguous, use 'SMS-UNASSIGNED' and set needs_clarification=true."
        ),
        output_type=SmsParsedCrewUpdate,
        input_guardrails=[prompt_injection_input_guardrail],
        output_guardrails=[sensitive_leak_guardrail],
    )


def build_receipt_ocr_agent(ctx: TLPToolContext) -> Agent[Any]:
    """Vision-capable structured agent extracting supplier receipt photos into expense drafts."""
    seen_hashes: set[str] = set()

    @tool(
        name_override="save_receipt_expense_draft",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def save_receipt_expense_draft(
        vendor: str,
        expense_date: str,
        total_amount: float,
        image_sha256: str,
        hst_amount: float | None = None,
        category: str = "materials",
        job_reference: str | None = None,
        worker_phone: str = "unknown",
    ) -> dict[str, Any]:
        """Save a parsed supplier receipt photo as a pending_office_review draft (deduped by image SHA-256)."""
        digest = image_sha256.strip().lower()
        if digest in seen_hashes:
            return {"ok": False, "error": "duplicate_receipt", "image_sha256": digest}
        draft_data = ReceiptExpenseDraft(
            vendor=vendor,
            expense_date=expense_date,
            total_amount=total_amount,
            hst_amount=hst_amount,
            category=category,
            job_reference=job_reference,
            image_sha256=digest,
        )
        seen_hashes.add(digest)
        record = ctx.store.create_draft(
            draft_type="crew_update",
            payload={"kind": "receipt_expense", **draft_data.model_dump()},
            created_by_phone=worker_phone,
            audit_actor=worker_phone,
            audit_action="tool.save_receipt_expense_draft",
        )
        return {"ok": True, "draft_id": record.draft_id, "state": record.state}

    return Agent(
        name="ReceiptOcrAgent",
        instructions=(
            "Extract vendor, date, total, HST (never assume 13% if unprinted), category, and optional "
            "job reference from supplier receipt images. Save as a draft for office review only — "
            "never claim an expense was posted to QuickBooks."
        ),
        tools=[save_receipt_expense_draft],
        output_type=ReceiptExpenseDraft,
        input_guardrails=[prompt_injection_input_guardrail],
        output_guardrails=[sensitive_leak_guardrail],
    )


def build_photo_annotation_agent(ctx: TLPToolContext) -> Agent[Any]:
    """Multimodal agent annotating crew site photos using ImageGenerationTool."""

    @tool(
        name_override="save_annotated_photo_draft",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def save_annotated_photo_draft(
        original_ref: str,
        instruction: str,
        annotated_ref: str,
        job_reference: str | None = None,
        worker_phone: str = "unknown",
    ) -> dict[str, Any]:
        """Save an annotated field photo draft linked to its original photo reference."""
        draft_data = AnnotatedPhotoDraft(
            original_ref=original_ref,
            instruction=instruction,
            annotated_ref=annotated_ref,
            job_reference=job_reference,
        )
        record = ctx.store.create_draft(
            draft_type="crew_update",
            payload={"kind": "annotated_photo", **draft_data.model_dump()},
            created_by_phone=worker_phone,
            audit_actor=worker_phone,
            audit_action="tool.save_annotated_photo_draft",
        )
        return {"ok": True, "draft_id": record.draft_id, "state": record.state}

    return Agent(
        name="PhotoAnnotationAgent",
        instructions=(
            "Annotate masonry site photos strictly according to the crew member's instructions "
            "using ImageGenerationTool, then store both original and annotated references as a draft."
        ),
        tools=[
            ImageGenerationTool(tool_config={"type": "image_generation", "quality": "medium"}),
            save_annotated_photo_draft,
        ],
        input_guardrails=[prompt_injection_input_guardrail],
        output_guardrails=[sensitive_leak_guardrail],
    )


def build_office_assistant_agent(
    ctx: TLPToolContext,
    *,
    vector_store_ids: list[str] | None = None,
    enable_web_search: bool = True,
    enable_code_interpreter: bool = True,
    vm_endpoint_url: str | None = None,
    mcp_servers: list[MCPServer] | None = None,
) -> Agent[Any]:
    """Office assistant for David/Barbara combining hosted tools, optional VM ComputerTool, MCP, and approvals."""

    @tool(
        name_override="propose_customer_email_draft",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def propose_customer_email_draft(
        job_number: str,
        template_type: str,
        subject: str,
        body_summary: str,
        actor_phone: str = "office",
    ) -> dict[str, Any]:
        """Propose a customer email draft (requires human approval; never sends email directly)."""
        draft_data = CustomerEmailDraft(
            job_number=job_number,
            template_type=template_type,
            subject=subject,
            body_summary=body_summary,
        )
        record = ctx.store.create_draft(
            draft_type="quote_request",
            payload={"kind": "customer_email", **draft_data.model_dump()},
            created_by_phone=actor_phone,
            audit_actor=actor_phone,
            audit_action="tool.propose_customer_email_draft",
        )
        return {"ok": True, "draft_id": record.draft_id, "state": record.state}

    tools: list[Any] = [propose_customer_email_draft]
    if vector_store_ids:
        tools.append(FileSearchTool(vector_store_ids=vector_store_ids))
    if enable_web_search:
        tools.append(WebSearchTool())
    if enable_code_interpreter:
        tools.append(
            CodeInterpreterTool(
                tool_config={"type": "code_interpreter", "container": {"type": "auto"}}
            )
        )
    if vm_endpoint_url:
        tools.append(ComputerTool(IsolatedVMComputer(vm_endpoint_url)))

    return Agent(
        name="TLPOfficeAssistant",
        instructions=(
            "Assist David and Barbara with Three Little Pigs Masonry job summaries, supplier lookups, "
            "report calculations, and draft customer communications. Never post directly to QuickBooks "
            "or send emails without explicit human approval."
        ),
        tools=tools,
        mcp_servers=list(mcp_servers or []),
        input_guardrails=[prompt_injection_input_guardrail],
        output_guardrails=[sensitive_leak_guardrail],
    )


__all__ = [
    "IsolatedVMComputer",
    "build_office_assistant_agent",
    "build_photo_annotation_agent",
    "build_receipt_ocr_agent",
    "build_sms_parser_agent",
    "extract_sms_crew_update",
]
