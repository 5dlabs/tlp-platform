"""Branded Three Little Pigs Masonry document generators (draft-only, HTML-renderable).

Matches Christine's 9 TLP PDF templates (1000212570 Ontario Ltd., HST #725076103):
- Quote (1-pg / 2-pg)
- Contract + standard Page 2 legal Addendum (WSIB, $2M liability, 2-yr warranty, 4-ft work radius)
- Work Order (strictly cost-free for field crews; fixes the legacy tlpigsm@gmail.cocomm typo)
- Invoice (line-item Subtotal + HST + Total computed deterministically in Python)
- Receipt (Project Total, Less Previous Payments, Previous Balance Due, Current Payment, Remaining)
- Letterhead (warranty, rectification, and formal customer notices)
"""

from __future__ import annotations

from html import escape
import math
from typing import Any, Literal

from tlp_core.access import Principal, require_role
from tlp_core.models import utc_now_iso
from tlp_core.phase4_tools import address_key
from tlp_core.tools import TLPToolContext, _draft_attr

TLP_COMPANY_NAME = "Three Little Pigs Masonry"
TLP_LEGAL_ENTITY = "a division of 1000212570 Ontario Ltd."
TLP_TAGLINE = "FULLY INSURED | WSIB CERTIFIED | 700+ POSITIVE REVIEWS | 50+ YEARS EXPERIENCE"
TLP_ADDRESS = "18 King Street East, Suite 1400, Toronto, Ontario M5C 1C4"
TLP_PHONE = "647-739-5237"
TLP_EMAIL = "tlpigsm@gmail.com"
TLP_WEBSITE = "threelittlepigsmasonry.ca"
TLP_HST_NUMBER = "#725076103"
ONTARIO_HST_RATE = 0.13

CONTRACT_ADDENDUM_CLAUSES: tuple[str, ...] = (
    "Three Little Pigs Masonry (1000212570 Ontario Ltd.) is covered by WSIB.",
    "We also carry $2,000,000 residential and commercial liability insurance.",
    "All work contracted to Three Little Pigs Masonry is to be paid according to contract details.",
    "Two (2) year warranty on workmanship and materials. Warranties as stated or until structural movement and/or work done by others affects our work, and/or when there is damage due to weather conditions.",
    "Please discuss any changes to your contract with management and not our workers on job site. Any additional work performed that has not been outlined in your contract may come with an additional charge.",
    "The Three Little Pigs Masonry workforce requires an immediate work area of a four foot radius. We do not take liability for damage to shrubbery in gardens in the immediate work area. Please dig out and set aside any plants or shrubs you would like to protect before our work begins.",
)

PAYMENT_METHODS_HTML = (
    "<ul>"
    f"<li>eTransfer (preferred) to {TLP_EMAIL}</li>"
    "<li>Wire Transfer (bank to bank transfer)</li>"
    "<li>Electronic Funds Transfer (EFT)</li>"
    "<li>Credit card payments upon request - surcharge applies</li>"
    "</ul>"
)


def _audit_actor(principal: Principal) -> str:
    return principal.phone_e164 or principal.role


def _header_html(doc_title: str, doc_date: str, meta_rows: list[tuple[str, str]] | None = None) -> str:
    meta = "".join(f"<div><strong>{escape(k)}:</strong> {escape(v)}</div>" for k, v in (meta_rows or []))
    return (
        "<header>"
        f"<h1>{escape(TLP_COMPANY_NAME)} — {escape(doc_title)}</h1>"
        f"<p>{escape(TLP_LEGAL_ENTITY)} | {escape(TLP_TAGLINE)}</p>"
        f"<p>{escape(TLP_WEBSITE)} | {escape(TLP_EMAIL)} | {escape(TLP_PHONE)} | Date: {escape(doc_date)}</p>"
        f"{meta}"
        "</header>"
    )


def _footer_html() -> str:
    return f"<footer>{escape(TLP_COMPANY_NAME)} | {escape(TLP_ADDRESS)} | {escape(TLP_PHONE)}</footer>"


def _validate_money(value: float, *, allow_zero: bool = False) -> float | None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value < 0 or (not allow_zero and value == 0):
        return None
    return round(float(value), 2)


def generate_quote_document(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    owner_name: str,
    service_address: str,
    phone: str,
    email: str,
    scope_of_work: str,
    quote_date: str = "",
    pages: Literal[1, 2] = 1,
) -> dict[str, Any]:
    """Generate a branded TLP Quote draft (1-page or 2-page layout) pending office approval."""
    if err := require_role(principal, "generate_quote_document"):
        return err
    doc_date = quote_date.strip() or utc_now_iso()[:10]
    html = (
        "<!doctype html><html><body>"
        + _header_html("QUOTE", doc_date)
        + f"<section><h2>CUSTOMER INFORMATION</h2><p>{escape(owner_name.strip())}<br/>"
        + f"{escape(service_address.strip())}<br/>{escape(phone.strip())} | {escape(email.strip())}</p></section>"
        + f"<section><h2>SCOPE OF WORK</h2><p>{escape(scope_of_work.strip())}</p></section>"
        + f"<section><h2>PAYMENTS</h2>{PAYMENT_METHODS_HTML}</section>"
        + _footer_html()
        + "</body></html>"
    )
    record = ctx.store.create_draft(
        draft_type="quote_document",
        payload={
            "owner_name": owner_name.strip(),
            "service_address": service_address.strip(),
            "address_key": address_key(service_address),
            "phone": phone.strip(),
            "email": email.strip(),
            "quote_date": doc_date,
            "scope_of_work": scope_of_work.strip(),
            "pages": pages,
            "html": html,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.generate_quote_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "pages": pages,
        "html": html,
    }


def generate_contract_document(
    ctx: TLPToolContext,
    *,
    principal: Principal,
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
    """Generate a branded TLP Contract + Page 2 Addendum draft with deterministic HST & deposit math."""
    if err := require_role(principal, "generate_contract_document"):
        return err
    clean_sub = _validate_money(subtotal)
    clean_dep = _validate_money(deposit_amount, allow_zero=True)
    if clean_sub is None or clean_dep is None or not (0.0 <= hst_rate <= 0.25):
        return {"ok": False, "error": "invalid_amount"}
    hst_amount = round(clean_sub * hst_rate, 2)
    total = round(clean_sub + hst_amount, 2)
    if clean_dep > total:
        return {"ok": False, "error": "deposit_exceeds_total"}
    completion_balance = round(total - clean_dep, 2)
    doc_date = contract_date.strip() or utc_now_iso()[:10]
    addendum_items = "".join(f"<li>{escape(c)}</li>" for c in CONTRACT_ADDENDUM_CLAUSES)
    html = (
        "<!doctype html><html><body>"
        + _header_html("CONTRACT", doc_date, [("Contract #", contract_number.strip())])
        + f"<section><h2>CUSTOMER INFORMATION</h2><p>{escape(owner_name.strip())}<br/>"
        + f"{escape(service_address.strip())}<br/>{escape(phone.strip())} | {escape(email.strip())}</p></section>"
        + f"<section><h2>SCOPE OF WORK</h2><p>{escape(scope_of_work.strip())}</p></section>"
        + "<section><h2>PRICING &amp; PAYMENT SCHEDULE</h2>"
        + f"<p>Subtotal: ${clean_sub:,.2f} | HST ({TLP_HST_NUMBER}): ${hst_amount:,.2f} | Total: ${total:,.2f}</p>"
        + f"<p>When work begins: ${clean_dep:,.2f} | At completion, please pay: ${completion_balance:,.2f}</p>"
        + "</section>"
        + "<section><h2>ACCEPTANCE</h2><p>I/We hereby accept this contract and authorize Three Little Pigs Masonry to proceed with the services as specified in this Contract.</p></section>"
        + f"<section><h2>ADDENDUM</h2><ul>{addendum_items}</ul><h3>PAYMENTS</h3>{PAYMENT_METHODS_HTML}</section>"
        + _footer_html()
        + "</body></html>"
    )
    record = ctx.store.create_draft(
        draft_type="contract_document",
        payload={
            "contract_number": contract_number.strip(),
            "owner_name": owner_name.strip(),
            "service_address": service_address.strip(),
            "address_key": address_key(service_address),
            "phone": phone.strip(),
            "email": email.strip(),
            "contract_date": doc_date,
            "scope_of_work": scope_of_work.strip(),
            "subtotal": clean_sub,
            "hst_number": TLP_HST_NUMBER,
            "hst_rate": hst_rate,
            "hst_amount": hst_amount,
            "total": total,
            "deposit_amount": clean_dep,
            "completion_balance": completion_balance,
            "html": html,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.generate_contract_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "subtotal": clean_sub,
        "hst_amount": hst_amount,
        "total": total,
        "deposit_amount": clean_dep,
        "completion_balance": completion_balance,
        "html": html,
    }


def generate_work_order_document(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    owner_name: str,
    service_address: str,
    primary_contact_phone: str,
    email: str,
    work_to_be_performed: str,
    job_reference: str = "",
    work_order_date: str = "",
) -> dict[str, Any]:
    """Generate a strictly cost-free crew Work Order draft (no prices, margins, or sub rates)."""
    if err := require_role(principal, "generate_work_order_document"):
        return err
    doc_date = work_order_date.strip() or utc_now_iso()[:10]
    meta = [("Job #", job_reference.strip().upper())] if job_reference.strip() else []
    html = (
        "<!doctype html><html><body>"
        + _header_html("WORK ORDER", doc_date, meta)
        + f"<section><h2>CUSTOMER INFORMATION</h2><p>{escape(owner_name.strip())}<br/>"
        + f"{escape(service_address.strip())}<br/>Primary Contact: {escape(primary_contact_phone.strip())} | {escape(email.strip())}</p></section>"
        + f"<section><h2>WORK TO BE PERFORMED</h2><p>{escape(work_to_be_performed.strip())}</p></section>"
        + _footer_html()
        + "</body></html>"
    )
    record = ctx.store.create_draft(
        draft_type="work_order",
        payload={
            "job_reference": job_reference.strip().upper(),
            "owner_name": owner_name.strip(),
            "service_address": service_address.strip(),
            "address_key": address_key(service_address),
            "primary_contact_phone": primary_contact_phone.strip(),
            "email": email.strip(),
            "work_order_date": doc_date,
            "work_to_be_performed": work_to_be_performed.strip(),
            "html": html,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.generate_work_order_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "html": html,
    }


def generate_invoice_document(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    invoice_number: str,
    contract_number: str,
    owner_name: str,
    service_address: str,
    phone: str,
    email: str,
    line_items: list[dict[str, Any]],
    hst_rate: float = ONTARIO_HST_RATE,
    invoice_date: str = "",
) -> dict[str, Any]:
    """Generate a branded TLP Invoice draft with deterministic line-item Subtotal, HST, and Total."""
    if err := require_role(principal, "generate_invoice_document"):
        return err
    if not line_items or not (0.0 <= hst_rate <= 0.25):
        return {"ok": False, "error": "invalid_input"}
    normalized_items: list[dict[str, Any]] = []
    running_subtotal = 0.0
    for item in line_items:
        desc = str(item.get("description", "")).strip()
        cost = _validate_money(float(item.get("cost", -1)), allow_zero=True)
        if not desc or cost is None:
            return {"ok": False, "error": "invalid_line_item"}
        normalized_items.append({"description": desc, "cost": cost})
        running_subtotal += cost
    subtotal = round(running_subtotal, 2)
    hst_amount = round(subtotal * hst_rate, 2)
    total = round(subtotal + hst_amount, 2)
    doc_date = invoice_date.strip() or utc_now_iso()[:10]
    rows_html = "".join(
        f"<tr><td>{escape(i['description'])}</td><td>${i['cost']:,.2f}</td></tr>"
        for i in normalized_items
    )
    html = (
        "<!doctype html><html><body>"
        + _header_html(
            "INVOICE",
            doc_date,
            [("Invoice #", invoice_number.strip()), ("Contract #", contract_number.strip())],
        )
        + f"<section><h2>CUSTOMER INFORMATION</h2><p>{escape(owner_name.strip())}<br/>"
        + f"{escape(service_address.strip())}<br/>{escape(phone.strip())} | {escape(email.strip())}</p></section>"
        + f"<table><thead><tr><th>DESCRIPTION</th><th>COST</th></tr></thead><tbody>{rows_html}</tbody></table>"
        + f"<p>Subtotal: ${subtotal:,.2f} | HST ({TLP_HST_NUMBER}): ${hst_amount:,.2f} | Total: ${total:,.2f}</p>"
        + f"<p>Payment due upon receipt.</p>{PAYMENT_METHODS_HTML}"
        + _footer_html()
        + "</body></html>"
    )
    record = ctx.store.create_draft(
        draft_type="invoice_document",
        payload={
            "invoice_number": invoice_number.strip(),
            "contract_number": contract_number.strip(),
            "owner_name": owner_name.strip(),
            "service_address": service_address.strip(),
            "address_key": address_key(service_address),
            "phone": phone.strip(),
            "email": email.strip(),
            "invoice_date": doc_date,
            "line_items": normalized_items,
            "subtotal": subtotal,
            "hst_number": TLP_HST_NUMBER,
            "hst_rate": hst_rate,
            "hst_amount": hst_amount,
            "total": total,
            "html": html,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.generate_invoice_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "subtotal": subtotal,
        "hst_amount": hst_amount,
        "total": total,
        "html": html,
    }


def generate_receipt_document(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    receipt_number: str,
    contract_number: str,
    owner_name: str,
    service_address: str,
    phone: str,
    email: str,
    project_total_tax_included: float,
    previous_payments: float,
    current_payment: float,
    payment_method: Literal["e-Transfer", "Credit Card", "Electronic Funds Transfer", "Wire Transfer"],
    description: str = "",
    notes: str = "",
    date_received: str = "",
) -> dict[str, Any]:
    """Generate a branded TLP Receipt draft with deterministic running-balance calculations."""
    if err := require_role(principal, "generate_receipt_document"):
        return err
    proj_total = _validate_money(project_total_tax_included)
    prev_paid = _validate_money(previous_payments, allow_zero=True)
    curr_paid = _validate_money(current_payment)
    if proj_total is None or prev_paid is None or curr_paid is None:
        return {"ok": False, "error": "invalid_amount"}
    previous_balance_due = round(proj_total - prev_paid, 2)
    remaining_balance = round(previous_balance_due - curr_paid, 2)
    if previous_balance_due < 0 or remaining_balance < 0:
        return {"ok": False, "error": "overpayment_detected"}
    doc_date = date_received.strip() or utc_now_iso()[:10]
    html = (
        "<!doctype html><html><body>"
        + _header_html(
            "RECEIPT",
            doc_date,
            [("Receipt #", receipt_number.strip()), ("Contract #", contract_number.strip())],
        )
        + f"<section><h2>CUSTOMER INFORMATION</h2><p>{escape(owner_name.strip())}<br/>"
        + f"{escape(service_address.strip())}<br/>{escape(phone.strip())} | {escape(email.strip())}</p></section>"
        + "<section><h2>PAYMENT INFORMATION</h2>"
        + f"<p>Date Received: {escape(doc_date)} | Method: {escape(payment_method)}</p>"
        + f"<p>Project Total (tax included): ${proj_total:,.2f} | Less Previous Payments: ${prev_paid:,.2f} | "
        + f"Previous Balance Due: ${previous_balance_due:,.2f} | Less Current Payment: ${curr_paid:,.2f} | "
        + f"Remaining Balance: ${remaining_balance:,.2f}</p>"
        + f"<p>{escape(description.strip())}</p><p>{escape(notes.strip())}</p>"
        + "</section>"
        + "<p>We thank you very much for your business! Please, follow us!</p>"
        + _footer_html()
        + "</body></html>"
    )
    record = ctx.store.create_draft(
        draft_type="receipt_document",
        payload={
            "receipt_number": receipt_number.strip(),
            "contract_number": contract_number.strip(),
            "owner_name": owner_name.strip(),
            "service_address": service_address.strip(),
            "address_key": address_key(service_address),
            "phone": phone.strip(),
            "email": email.strip(),
            "date_received": doc_date,
            "payment_method": payment_method,
            "project_total_tax_included": proj_total,
            "previous_payments": prev_paid,
            "previous_balance_due": previous_balance_due,
            "current_payment": curr_paid,
            "remaining_balance": remaining_balance,
            "description": description.strip(),
            "notes": notes.strip(),
            "html": html,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.generate_receipt_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "previous_balance_due": previous_balance_due,
        "remaining_balance": remaining_balance,
        "html": html,
    }


def generate_letterhead_document(
    ctx: TLPToolContext,
    *,
    principal: Principal,
    recipient_name: str,
    subject: str,
    body: str,
    service_address: str = "",
    letter_date: str = "",
) -> dict[str, Any]:
    """Generate a formal branded TLP Letterhead draft for warranty, rectification, or customer notices."""
    if err := require_role(principal, "generate_letterhead_document"):
        return err
    doc_date = letter_date.strip() or utc_now_iso()[:10]
    html = (
        "<!doctype html><html><body>"
        + _header_html("LETTER", doc_date, [("To", recipient_name.strip()), ("Re", subject.strip())])
        + f"<section><p>{escape(body.strip())}</p></section>"
        + _footer_html()
        + "</body></html>"
    )
    record = ctx.store.create_draft(
        draft_type="letterhead_document",
        payload={
            "recipient_name": recipient_name.strip(),
            "service_address": service_address.strip(),
            "address_key": address_key(service_address) if service_address.strip() else "",
            "subject": subject.strip(),
            "body": body.strip(),
            "letter_date": doc_date,
            "html": html,
        },
        created_by_phone=principal.phone_e164,
        audit_actor=_audit_actor(principal),
        audit_action="tool.generate_letterhead_document",
    )
    return {
        "ok": True,
        "draft_id": _draft_attr(record, "draft_id"),
        "state": _draft_attr(record, "state"),
        "html": html,
    }


__all__ = [
    "CONTRACT_ADDENDUM_CLAUSES",
    "ONTARIO_HST_RATE",
    "TLP_ADDRESS",
    "TLP_COMPANY_NAME",
    "TLP_EMAIL",
    "TLP_HST_NUMBER",
    "TLP_LEGAL_ENTITY",
    "TLP_PHONE",
    "TLP_WEBSITE",
    "generate_contract_document",
    "generate_invoice_document",
    "generate_letterhead_document",
    "generate_quote_document",
    "generate_receipt_document",
    "generate_work_order_document",
]
