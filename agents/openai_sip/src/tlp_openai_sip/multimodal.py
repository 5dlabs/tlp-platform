"""Async text & multimodal OpenAI Agents for SMS/MMS parsing, receipt OCR, photo annotation, and office workflows."""

from __future__ import annotations

from collections.abc import Sequence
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

from tlp_core.access import Principal, TOOL_ROLES
from tlp_core.documents import (
    ONTARIO_HST_RATE,
    generate_contract_document,
    generate_quote_document,
    generate_work_order_document,
)
from tlp_core.models import (
    AnnotatedPhotoDraft,
    CustomerEmailDraft,
    IntakeEvent,
    ReceiptExpenseDraft,
    SmsParsedCrewUpdate,
)
from tlp_core.ops_tools import (
    address_get_dossier,
    dispatch_check_readiness,
    leads_list_unanswered,
    materials_lookup_job_spec,
    quotes_list_stale_and_close_rate,
    warranty_list_and_log_deficiency,
)
from tlp_core.phase4_tools import (
    RoutedDispatch,
    attach_customer_photo,
    crew_assign_job,
    crew_get_schedule,
    draft_invoice_reminder,
    generate_daily_brief,
    generate_estimate_document,
    place_customer_callback,
    route_with_decision_model,
    send_customer_sms_link,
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
        _, is_dup = ctx.store.record_intake_event(
            IntakeEvent(
                source="receipt_sha256",
                external_id=bound_digest,
                caller_phone=worker.phone_e164,
                payload={"stage": "claimed"},
            )
        )
        if is_dup:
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
    """Persist ``image_generation_call.result`` items server-side as ``annotated_photo`` drafts.

    Note: Phase 4 wires object-storage persistence for raw base64 bytes; this helper enforces
    active worker authorization and records the digest and byte length without bloating the store.
    """
    bound_phone = normalize_phone_e164(trusted_worker_phone)
    worker = ctx.store.get_active_worker(bound_phone) if bound_phone else None
    if worker is None:
        ctx.store.append_audit(
            actor=bound_phone or "unknown",
            action="tool.save_annotated_photo_draft.denied",
            target_id=job_reference,
            details={"reason": "phone_not_allowlisted"},
        )
        return []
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
    principal: Principal,
    allowed_tools: Sequence[str] | None = None,
    intent_framing: str = "",
    vector_store_ids: list[str] | None = None,
    enable_web_search: bool = True,
    enable_code_interpreter: bool = True,
    vm_endpoint_url: str | None = None,
    mcp_servers: list[MCPServer] | None = None,
) -> Agent[Any]:
    """Office assistant for David/Barbara combining role-filtered Phase 4 tools, hosted tools, VM, and MCP."""
    bound_actor = principal.phone_e164 or principal.role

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
            created_by_phone=principal.phone_e164,
            audit_actor=bound_actor,
            audit_action="tool.propose_customer_email_draft",
        )
        return {
            "ok": True,
            "draft_id": _draft_attr(record, "draft_id"),
            "state": _draft_attr(record, "state"),
        }

    @tool(
        name_override="crew_assign_job",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def crew_assign_job_tool(
        worker_phone: str,
        job_reference: str,
        work_date: str,
        start_time: str,
        materials_note: str = "",
    ) -> dict[str, Any]:
        """Create a crew dispatch assignment draft for a specific worker, job, date, and start time."""
        return crew_assign_job(
            ctx,
            principal=principal,
            worker_phone=worker_phone,
            job_reference=job_reference,
            work_date=work_date,
            start_time=start_time,
            materials_note=materials_note,
        )

    @tool(
        name_override="crew_get_schedule",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def crew_get_schedule_tool(
        work_date: str | None = None,
        worker_phone: str | None = None,
    ) -> dict[str, Any]:
        """Read store-backed crew assignments filtered by date and/or worker phone."""
        return crew_get_schedule(
            ctx,
            principal=principal,
            work_date=work_date,
            worker_phone=worker_phone,
        )

    @tool(
        name_override="attach_customer_photo",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def attach_customer_photo_tool(
        customer_name: str,
        service_address: str,
        photo_ref: str,
        job_reference: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Attach an inbound or annotated photo to a customer/address file."""
        return attach_customer_photo(
            ctx,
            principal=principal,
            customer_name=customer_name,
            service_address=service_address,
            photo_ref=photo_ref,
            job_reference=job_reference,
            note=note,
        )

    @tool(
        name_override="generate_estimate_document",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def generate_estimate_document_tool(
        customer_name: str,
        service_address: str,
        work_type: str,
        scope_notes: str,
    ) -> dict[str, Any]:
        """Pre-draft a client-facing estimate linked to stored customer/address photos."""
        return generate_estimate_document(
            ctx,
            principal=principal,
            customer_name=customer_name,
            service_address=service_address,
            work_type=work_type,
            scope_notes=scope_notes,
        )

    @tool(
        name_override="send_customer_sms_link",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def send_customer_sms_link_tool(
        customer_phone: str,
        message_body: str,
        include_photo_upload_link: bool = False,
    ) -> dict[str, Any]:
        """Stage an outbound customer SMS/RCS message and optional photo upload link draft."""
        return send_customer_sms_link(
            ctx,
            principal=principal,
            customer_phone=customer_phone,
            message_body=message_body,
            include_photo_upload_link=include_photo_upload_link,
        )

    @tool(
        name_override="place_customer_callback",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def place_customer_callback_tool(
        customer_phone: str,
        customer_name: str,
        purpose: str,
        scheduled_for: str,
    ) -> dict[str, Any]:
        """Stage an outbound voice callback draft for office approval."""
        return place_customer_callback(
            ctx,
            principal=principal,
            customer_phone=customer_phone,
            customer_name=customer_name,
            purpose=purpose,
            scheduled_for=scheduled_for,
        )

    @tool(
        name_override="draft_invoice_reminder",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def draft_invoice_reminder_tool(
        invoice_number: str,
        customer_email: str,
        balance_due: float,
        days_overdue: int,
    ) -> dict[str, Any]:
        """Stage an overdue-invoice reminder draft for office approval."""
        return draft_invoice_reminder(
            ctx,
            principal=principal,
            invoice_number=invoice_number,
            customer_email=customer_email,
            balance_due=balance_due,
            days_overdue=days_overdue,
        )

    @tool(
        name_override="generate_daily_brief",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def generate_daily_brief_tool(brief_date: str | None = None) -> dict[str, Any]:
        """Generate a role-scoped Daily Brief for the authenticated principal."""
        return generate_daily_brief(ctx, principal=principal, brief_date=brief_date)

    @tool(
        name_override="generate_quote_document",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def generate_quote_document_tool(
        owner_name: str,
        service_address: str,
        phone: str,
        email: str,
        scope_of_work: str,
        quote_date: str = "",
        pages: Literal[1, 2] = 1,
    ) -> dict[str, Any]:
        """Generate a branded TLP Quote draft (1-page or 2-page layout) pending office approval."""
        return generate_quote_document(
            ctx,
            principal=principal,
            owner_name=owner_name,
            service_address=service_address,
            phone=phone,
            email=email,
            scope_of_work=scope_of_work,
            quote_date=quote_date,
            pages=pages,
        )

    @tool(
        name_override="generate_contract_document",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def generate_contract_document_tool(
        contract_number: str,
        owner_name: str,
        service_address: str,
        phone: str,
        email: str,
        scope_of_work: str,
        subtotal: float,
        deposit_amount: float = 0.0,
        hst_rate: float = ONTARIO_HST_RATE,
        contract_date: str = "",
    ) -> dict[str, Any]:
        """Generate a branded TLP Contract + Page 2 Addendum draft with deterministic HST and deposit math."""
        return generate_contract_document(
            ctx,
            principal=principal,
            contract_number=contract_number,
            owner_name=owner_name,
            service_address=service_address,
            phone=phone,
            email=email,
            scope_of_work=scope_of_work,
            subtotal=subtotal,
            deposit_amount=deposit_amount,
            hst_rate=hst_rate,
            contract_date=contract_date,
        )

    @tool(
        name_override="generate_work_order_document",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def generate_work_order_document_tool(
        owner_name: str,
        service_address: str,
        primary_contact_phone: str,
        email: str,
        work_to_be_performed: str,
        job_reference: str = "",
        work_order_date: str = "",
    ) -> dict[str, Any]:
        """Generate a strictly cost-free crew Work Order draft pending office approval."""
        return generate_work_order_document(
            ctx,
            principal=principal,
            owner_name=owner_name,
            service_address=service_address,
            primary_contact_phone=primary_contact_phone,
            email=email,
            work_to_be_performed=work_to_be_performed,
            job_reference=job_reference,
            work_order_date=work_order_date,
        )

    @tool(
        name_override="dispatch_check_readiness",
        strict_mode=False,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def dispatch_check_readiness_tool(
        upcoming_jobs: list[dict[str, Any]],
        within_hours: int = 72,
    ) -> dict[str, Any]:
        """Audit upcoming jobs for 72h pre-dispatch gates (contract, deposit, materials, bin, sub)."""
        return dispatch_check_readiness(
            principal=principal,
            upcoming_jobs=upcoming_jobs,
            within_hours=within_hours,
        )

    @tool(
        name_override="materials_lookup_job_spec",
        strict_mode=False,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def materials_lookup_job_spec_tool(
        job_specs: list[dict[str, Any]],
        query: str,
        yard_stock: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Look up stone, brick, colour, and mortar specs for a job or address and check yard stock."""
        return materials_lookup_job_spec(
            principal=principal,
            job_specs=job_specs,
            query=query,
            yard_stock=yard_stock,
        )

    @tool(
        name_override="address_get_dossier",
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def address_get_dossier_tool(service_address: str) -> dict[str, Any]:
        """Assemble a chronological per-address dossier across quotes, photos, contracts, WOs, invoices, receipts, and deficiencies."""
        return address_get_dossier(
            ctx,
            principal=principal,
            service_address=service_address,
        )

    @tool(
        name_override="warranty_list_and_log_deficiency",
        needs_approval=True,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def warranty_list_and_log_deficiency_tool(
        job_number: str = "",
        description: str = "",
        deficiency_cost: float = 0.0,
        service_address: str = "",
        list_only: bool = False,
    ) -> dict[str, Any]:
        """Log a new warranty/deficiency draft or list existing deficiency records with total cost."""
        return warranty_list_and_log_deficiency(
            ctx,
            principal=principal,
            job_number=job_number,
            description=description,
            deficiency_cost=deficiency_cost,
            service_address=service_address,
            list_only=list_only,
        )

    @tool(
        name_override="quotes_list_stale_and_close_rate",
        strict_mode=False,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def quotes_list_stale_and_close_rate_tool(
        quotes: list[dict[str, Any]],
        older_than_days: int = 7,
    ) -> dict[str, Any]:
        """Return open quotes older than older_than_days plus overall and per-estimator close rates."""
        return quotes_list_stale_and_close_rate(
            principal=principal,
            quotes=quotes,
            older_than_days=older_than_days,
        )

    @tool(
        name_override="leads_list_unanswered",
        strict_mode=False,
        tool_input_guardrails=[draft_only_tool_input_guardrail],
        tool_output_guardrails=[scrub_sensitive_tool_output_guardrail],
    )
    def leads_list_unanswered_tool(
        leads: list[dict[str, Any]],
        since_hours: float = 24.0,
    ) -> dict[str, Any]:
        """List leads that have not received a first response within since_hours."""
        return leads_list_unanswered(
            principal=principal,
            leads=leads,
            since_hours=since_hours,
        )

    domain_tools: list[tuple[str, Any]] = [
        ("propose_customer_email_draft", propose_customer_email_draft),
        ("crew_assign_job", crew_assign_job_tool),
        ("crew_get_schedule", crew_get_schedule_tool),
        ("attach_customer_photo", attach_customer_photo_tool),
        ("generate_estimate_document", generate_estimate_document_tool),
        ("send_customer_sms_link", send_customer_sms_link_tool),
        ("place_customer_callback", place_customer_callback_tool),
        ("draft_invoice_reminder", draft_invoice_reminder_tool),
        ("generate_daily_brief", generate_daily_brief_tool),
        ("generate_quote_document", generate_quote_document_tool),
        ("generate_contract_document", generate_contract_document_tool),
        ("generate_work_order_document", generate_work_order_document_tool),
        ("dispatch_check_readiness", dispatch_check_readiness_tool),
        ("materials_lookup_job_spec", materials_lookup_job_spec_tool),
        ("address_get_dossier", address_get_dossier_tool),
        ("warranty_list_and_log_deficiency", warranty_list_and_log_deficiency_tool),
        ("quotes_list_stale_and_close_rate", quotes_list_stale_and_close_rate_tool),
        ("leads_list_unanswered", leads_list_unanswered_tool),
    ]
    allowed_set = set(allowed_tools) if allowed_tools is not None else None
    tools: list[Any] = [
        tool_obj
        for name, tool_obj in domain_tools
        if principal.role in TOOL_ROLES.get(name, frozenset())
        and (allowed_set is None or name in allowed_set)
    ]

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

    instructions = (
        "Assist David and Barbara with Three Little Pigs Masonry job summaries, supplier lookups, "
        "report calculations, and draft customer communications. Never post directly to QuickBooks "
        "or send emails without explicit human approval."
    )
    if intent_framing.strip():
        instructions = f"{instructions}\nCurrent dispatch framing: {intent_framing.strip()}"

    return Agent(
        name="TLPOfficeAssistant",
        instructions=instructions,
        tools=tools,
        mcp_servers=list(mcp_servers or []),
        input_guardrails=[prompt_injection_input_guardrail],
        output_guardrails=[sensitive_leak_guardrail],
    )


def build_routed_office_agent(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    raw_utterance: str,
    **kwargs: Any,
) -> tuple[Agent[Any], RoutedDispatch]:
    """Run two-stage Decision Model dispatch and build a pruned, role-filtered office Agent.

    Callers invoke the returned agent as a fresh turn via ``Runner.run(agent, dispatch.raw_utterance)``
    so the downstream worker LLM always sees the verbatim user utterance alongside narrowed tools.
    """
    dispatch = route_with_decision_model(raw_utterance, principal_role=principal.role)
    if dispatch.route == "escalate" or dispatch.escalate_to_office:
        agent = build_office_assistant_agent(
            ctx,
            principal=principal,
            allowed_tools=(),
            intent_framing="summarize and escalate to office",
            **kwargs,
        )
        return agent, dispatch

    agent = build_office_assistant_agent(
        ctx,
        principal=principal,
        allowed_tools=dispatch.allowed_tools,
        intent_framing=dispatch.intent_framing,
        **kwargs,
    )
    return agent, dispatch


__all__ = [
    "IsolatedVMComputer",
    "build_office_assistant_agent",
    "build_photo_annotation_agent",
    "build_receipt_ocr_agent",
    "build_routed_office_agent",
    "build_sms_parser_agent",
    "extract_and_save_annotated_photos",
    "extract_sms_crew_update",
]
