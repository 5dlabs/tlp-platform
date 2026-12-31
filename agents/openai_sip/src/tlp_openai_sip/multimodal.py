"""Async text & multimodal OpenAI Agents for SMS/MMS parsing, receipt OCR, photo annotation, and office workflows."""

from __future__ import annotations

from datetime import date, datetime
import hashlib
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

from tlp_core.office import Line, Office, Receivable
from tlp_core.surreal_store import SurrealStore
from tlp_core.models import (
    AnnotatedPhotoDraft,
    CustomerEmailDraft,
    IntakeEvent,
    ReceiptExpenseDraft,
    SmsParsedCrewUpdate,
)
from tlp_core.security import normalize_phone_e164
from tlp_core.tools import TLPToolContext, _draft_attr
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


def build_receipt_ocr_agent(
    ctx: TLPToolContext,
    *,
    trusted_worker_phone: str = "",
    media_sha256: str = "",
) -> Agent[Any]:
    """Vision-capable structured agent extracting supplier receipt photos into expense drafts.

    ``trusted_worker_phone`` and ``media_sha256`` are bound server-side (never LLM arguments)
    so workers cannot spoof identity and duplicate receipts are deduplicated durably in the store.
    """
    bound_phone = normalize_phone_e164(trusted_worker_phone)
    bound_digest = media_sha256.strip().lower()

    @tool(
        name_override="save_receipt_expense_draft",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def save_receipt_expense_draft(
        vendor: str,
        expense_date: str,
        total_amount: float,
        hst_amount: float | None = None,
        category: str = "materials",
        job_reference: str | None = None,
    ) -> dict[str, Any]:
        """Save a parsed supplier receipt photo as a pending_office_review draft (deduped by server SHA-256)."""
        worker = ctx.store.get_active_worker(bound_phone) if bound_phone else None
        if worker is None:
            ctx.store.append_audit(
                actor=bound_phone or "unknown",
                action="tool.save_receipt_expense_draft.denied",
                target_id=bound_digest or None,
                details={"reason": "phone_not_allowlisted"},
            )
            return {
                "ok": False,
                "error": "unauthorized_worker",
                "message": "This phone number is not authorized to submit receipt expenses.",
            }
        if not bound_digest:
            return {"ok": False, "error": "missing_media_sha256"}
        if ctx.store.has_intake_event("receipt_sha256", bound_digest):
            return {"ok": False, "error": "duplicate_receipt", "image_sha256": bound_digest}

        draft_data = ReceiptExpenseDraft(
            vendor=vendor,
            expense_date=expense_date,
            total_amount=total_amount,
            hst_amount=hst_amount,
            category=category,
            job_reference=job_reference,
            image_sha256=bound_digest,
        )
        record = ctx.store.create_draft(
            draft_type="receipt_expense",
            payload=draft_data.model_dump(),
            created_by_phone=worker.phone_e164,
            audit_actor=worker.phone_e164,
            audit_action="tool.save_receipt_expense_draft",
        )
        ctx.store.record_intake_event(
            IntakeEvent(
                source="receipt_sha256",
                external_id=bound_digest,
                caller_phone=worker.phone_e164,
                payload={"draft_id": _draft_attr(record, "draft_id")},
            )
        )
        return {
            "ok": True,
            "draft_id": _draft_attr(record, "draft_id"),
            "state": _draft_attr(record, "state"),
        }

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


def extract_and_save_annotated_photos(
    ctx: TLPToolContext,
    run_result: Any,
    *,
    original_ref: str,
    instruction: str,
    trusted_worker_phone: str,
    job_reference: str | None = None,
) -> list[dict[str, Any]]:
    """Persist ``image_generation_call.result`` items server-side as ``annotated_photo`` drafts."""
    bound_phone = normalize_phone_e164(trusted_worker_phone)
    saved: list[dict[str, Any]] = []
    for item in getattr(run_result, "new_items", []) or []:
        raw = getattr(item, "raw_item", None)
        item_type = getattr(raw, "type", None) or (raw.get("type") if isinstance(raw, dict) else None)
        if item_type != "image_generation_call":
            continue
        b64_result = getattr(raw, "result", None) if not isinstance(raw, dict) else raw.get("result")
        if not isinstance(b64_result, str) or not b64_result:
            continue
        digest = hashlib.sha256(b64_result.encode("utf-8")).hexdigest()[:16]
        annotated_ref = f"inline_image_sha256:{digest}"
        draft_data = AnnotatedPhotoDraft(
            original_ref=original_ref,
            instruction=instruction,
            annotated_ref=annotated_ref,
            job_reference=job_reference,
        )
        record = ctx.store.create_draft(
            draft_type="annotated_photo",
            payload={**draft_data.model_dump(), "result_sha256": digest, "result_bytes_len": len(b64_result)},
            created_by_phone=bound_phone or "unknown",
            audit_actor=bound_phone or "unknown",
            audit_action="tool.save_annotated_photo_draft",
        )
        saved.append({"draft_id": _draft_attr(record, "draft_id"), "annotated_ref": annotated_ref})
    return saved


def build_photo_annotation_agent(ctx: TLPToolContext) -> Agent[Any]:
    """Multimodal agent annotating crew site photos using ImageGenerationTool.

    Server code persists generated image bytes via ``extract_and_save_annotated_photos``.
    """
    del ctx
    return Agent(
        name="PhotoAnnotationAgent",
        instructions=(
            "Annotate masonry site photos strictly according to the crew member's instructions "
            "using ImageGenerationTool. Describe the annotations made concisely."
        ),
        tools=[
            ImageGenerationTool(tool_config={"type": "image_generation", "quality": "medium"}),
        ],
        input_guardrails=[prompt_injection_input_guardrail],
        output_guardrails=[sensitive_leak_guardrail],
    )


def build_office_assistant_agent(
    ctx: TLPToolContext,
    *,
    trusted_actor_phone: str = "office",
    balances: list[Receivable] | None = None,
    vector_store_ids: list[str] | None = None,
    enable_web_search: bool = True,
    enable_code_interpreter: bool = True,
    vm_endpoint_url: str | None = None,
    mcp_servers: list[MCPServer] | None = None,
) -> Agent[Any]:
    """Office assistant for David/Barbara combining hosted tools, optional VM ComputerTool, MCP, and approvals."""
    bound_actor = normalize_phone_e164(trusted_actor_phone) or trusted_actor_phone.strip() or "office"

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
    ) -> dict[str, Any]:
        """Propose a customer email draft (requires human approval; never sends email directly)."""
        draft_data = CustomerEmailDraft(
            job_number=job_number,
            template_type=template_type,
            subject=subject,
            body_summary=body_summary,
        )
        record = ctx.store.create_draft(
            draft_type="customer_email",
            payload=draft_data.model_dump(),
            created_by_phone=bound_actor,
            audit_actor=bound_actor,
            audit_action="tool.propose_customer_email_draft",
        )
        return {
            "ok": True,
            "draft_id": _draft_attr(record, "draft_id"),
            "state": _draft_attr(record, "state"),
        }

    tools: list[Any] = [propose_customer_email_draft]
    if isinstance(ctx.store, SurrealStore):
        office = Office(ctx.store, bound_actor, balances)
        worker = ctx.store.get_active_worker(bound_actor)
        role = worker.role.lower() if worker and not ctx.store.is_blocked(bound_actor) else ""
        common = role in {"admin", "office"}

        def propose_estimate(job_number: str, photo_ids: list[str], lines: list[Line]) -> dict:
            """Build a draft estimate from job photo IDs and staff-supplied CAD cent prices."""
            return office.estimate(job_number, photo_ids, lines)

        def propose_invoice(estimate_id: str, issued: str, due: str) -> dict:
            """Draft an invoice from an approved estimate with ISO dates."""
            return office.invoice(estimate_id, date.fromisoformat(issued), date.fromisoformat(due))

        def daily_billing(as_of: str) -> dict:
            """List invoice work and supplied receivables for an ISO date. Null means unavailable."""
            return office.daily_billing(date.fromisoformat(as_of))

        def crew_schedule(day: str) -> list[dict]:
            """Show pending and approved crew assignments on a UTC ISO date."""
            return office.schedule(date.fromisoformat(day))

        def propose_shift(job_number: str, worker_phone: str, start: str, end: str) -> dict:
            """Reserve a crew shift for review using ISO timestamps with timezone offsets."""
            return office.shift(
                job_number, worker_phone, datetime.fromisoformat(start), datetime.fromisoformat(end)
            )

        def propose_contact(
            job_number: str, channel: Literal["callback", "rcs_message"], reason: str, consent_ref: str
        ) -> dict:
            """Draft a callback purpose or RCS body using recorded consent. Never contact anyone."""
            return office.contact(job_number, channel, reason, consent_ref)

        proposals = []
        if common or role == "estimator":
            proposals.append(propose_estimate)
        if common or role == "billing":
            proposals.extend([propose_invoice, daily_billing])
        if common or role == "dispatcher":
            proposals.extend([propose_shift, crew_schedule])
        if common or role in {"billing", "dispatcher"}:
            proposals.append(propose_contact)
        for fn in proposals:
            tools.append(
                tool(
                    needs_approval=fn not in (daily_billing, crew_schedule),
                    tool_input_guardrails=[draft_only_tool_input_guardrail],
                    tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
                )(fn)
            )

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
    "extract_and_save_annotated_photos",
    "extract_sms_crew_update",
]
