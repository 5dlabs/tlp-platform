"""Deterministic importers for Christine's 21-column Lead & Job Tracker CSV and per-address iCloud Drive archive.

Design boundaries:
- Operational metadata and 6-category job budgets only — zero second financial ledger.
- Customer-facing ``next_step`` strings never include subcontractor costs, materials costs, or profit margins.
- All filesystem scans enforce strict path containment via ``Path.is_relative_to``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
from typing import Any

from tlp_core.models import JobCardBudget, JobRecordModel
from tlp_core.phase4_tools import address_key
from tlp_core.security import normalize_phone_e164
from tlp_core.surreal_store import SurrealStore

PHOTO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".heic",
        ".heif",
        ".webp",
        ".gif",
        ".tif",
        ".tiff",
        ".bmp",
    }
)

DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".csv",
        ".txt",
        ".rtf",
        ".pages",
        ".numbers",
        ".odt",
        ".ods",
    }
)

_IGNORED_FOLDER_NAMES: frozenset[str] = frozenset({"__MACOSX"})
_SUMMARY_ROW_LABELS: frozenset[str] = frozenset({"total", "totals", "grand total", "subtotal", "summary"})


def _normalize_header(raw: str) -> str:
    return " ".join(raw.lstrip("\ufeff").strip().lower().split())


def parse_money(raw: str | int | float | None) -> float:
    """Parse a currency string into a float.

    Handles formats such as ``"$12,345.67"``, ``"(500)"``, ``"($1,250.50)"``,
    ``"-$400"``, empty strings, and invalid text (returning ``0.0``).
    """
    if raw is None or isinstance(raw, bool):
        return 0.0
    if isinstance(raw, (int, float)):
        val = float(raw)
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return 0.0 if val == 0.0 else val

    text = str(raw).strip()
    if not text:
        return 0.0

    # Allow currency symbol before accounting parentheses, e.g. "$(500)"
    if text.startswith("$"):
        text = text[1:].strip()

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    text = text.replace("$", "").replace(",", "").strip()
    if not text:
        return 0.0
    if negative and text.startswith(("-", "+")):
        return 0.0

    try:
        value = float(text)
    except ValueError:
        return 0.0

    if math.isnan(value) or math.isinf(value):
        return 0.0
    if negative:
        value = -value
    return 0.0 if value == 0.0 else value


def _first_nonempty(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        val = row.get(key, "").strip()
        if val:
            return val
    return ""


def _synthetic_lead_job_number(customer_name: str, addr_key: str, lead_received_date: str) -> str:
    seed = f"{customer_name.strip().lower()}|{addr_key}|{lead_received_date.strip().lower()}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8].upper()
    return f"LEAD-{digest}"


def _build_customer_safe_next_step(
    *,
    full_address: str,
    estimator: str,
    team: str,
    follow_up_1: str,
    follow_up_2: str,
    lead_route: str,
    lead_source: str,
) -> str:
    """Build a concise operational summary strictly excluding costs and margins."""
    parts: list[str] = []
    if full_address:
        parts.append(full_address)
    if estimator:
        parts.append(f"estimator={estimator}")
    if team:
        parts.append(f"team={team}")
    if follow_up_1:
        parts.append(f"fu1={follow_up_1}")
    if follow_up_2:
        parts.append(f"fu2={follow_up_2}")
    if lead_route:
        parts.append(f"route={lead_route}")
    if lead_source:
        parts.append(f"source={lead_source}")
    return " | ".join(parts)[:240]


def import_lead_tracker_csv(csv_text: str, *, store: SurrealStore) -> dict[str, Any]:
    """Import Christine's 21-column Lead & Job Tracker CSV idempotently into ``SurrealStore``.

    Maps ``Materials $``, ``Sub $``, and ``Net Contract $`` (falling back to ``Total Contract $``
    when ``Net Contract $`` is blank) into ``JobRecordModel`` with a 6-category ``JobCardBudget``.

    Returns:
        ``{"imported_count": int, "skipped_count": int, "total_contract_value": float, "jobs": list[dict]}``
    """
    cleaned_csv = csv_text.lstrip("\ufeff")
    if not cleaned_csv.strip():
        return {
            "imported_count": 0,
            "skipped_count": 0,
            "total_contract_value": 0.0,
            "jobs": [],
        }

    reader = csv.DictReader(io.StringIO(cleaned_csv))
    imported_count = 0
    skipped_count = 0
    total_contract_value = 0.0
    jobs: list[dict[str, Any]] = []

    for raw_row in reader:
        norm_row = {
            _normalize_header(k): (v or "").strip()
            for k, v in raw_row.items()
            if k is not None
        }
        if not any(norm_row.values()):
            skipped_count += 1
            continue

        customer_name = _first_nonempty(norm_row, "customer name")
        lead_received_date = _first_nonempty(norm_row, "lead received date")
        lead_route = _first_nonempty(norm_row, "lead route")
        lead_source = _first_nonempty(norm_row, "lead source")
        street_address = _first_nonempty(norm_row, "street address")
        city = _first_nonempty(norm_row, "city")
        estimator = _first_nonempty(norm_row, "estimator")
        lead_status = _first_nonempty(norm_row, "lead status")
        follow_up_1 = _first_nonempty(norm_row, "f/u 1")
        follow_up_2 = _first_nonempty(norm_row, "f/u 2")
        team = _first_nonempty(norm_row, "team")
        total_contract_raw = _first_nonempty(norm_row, "total contract $")
        sub_raw = _first_nonempty(norm_row, "sub $")
        materials_raw = _first_nonempty(norm_row, "materials $")
        net_contract_raw = _first_nonempty(norm_row, "net contract $")
        profit_margin_raw = _first_nonempty(norm_row, "profit margin $")
        job_number_raw = _first_nonempty(norm_row, "job number")
        phone_raw = _first_nonempty(norm_row, "phone", "customer phone", "phone number")
        work_type_raw = _first_nonempty(norm_row, "work type", "scope", "job type")

        if not job_number_raw and not customer_name and not street_address:
            skipped_count += 1
            continue
        if not job_number_raw and not street_address and customer_name.lower() in _SUMMARY_ROW_LABELS:
            skipped_count += 1
            continue

        full_address = ", ".join(part for part in (street_address, city) if part)
        norm_addr_key = address_key(full_address) if full_address else ""

        if job_number_raw:
            job_number = job_number_raw.strip().upper()[:64]
        else:
            job_number = _synthetic_lead_job_number(customer_name, norm_addr_key, lead_received_date)

        total_contract = parse_money(total_contract_raw)
        sub_cost = parse_money(sub_raw)
        materials_cost = parse_money(materials_raw)
        net_contract = parse_money(net_contract_raw)
        profit_margin = parse_money(profit_margin_raw)

        contract_amount_net = max(0.0, net_contract) if net_contract_raw else max(0.0, total_contract)
        budgets = JobCardBudget(
            materials=max(0.0, materials_cost),
            subcontractors=max(0.0, sub_cost),
        )

        next_step = _build_customer_safe_next_step(
            full_address=full_address,
            estimator=estimator,
            team=team,
            follow_up_1=follow_up_1,
            follow_up_2=follow_up_2,
            lead_route=lead_route,
            lead_source=lead_source,
        )

        record = JobRecordModel(
            job_number=job_number,
            customer_id=customer_name[:120],
            customer_phone_e164=normalize_phone_e164(phone_raw) if phone_raw else "",
            work_type=work_type_raw[:80] if work_type_raw else "masonry",
            contract_amount_net=contract_amount_net,
            budgets=budgets,
            status=lead_status.lower()[:64] if lead_status else "open",
            scheduled_window=None,
            next_step=next_step,
        )
        stored = store.upsert_job(record)

        imported_count += 1
        total_contract_value += stored.contract_amount_net
        jobs.append(
            {
                "job_number": stored.job_number,
                "customer_name": customer_name,
                "street_address": street_address,
                "city": city,
                "address_key": norm_addr_key,
                "lead_received_date": lead_received_date,
                "lead_route": lead_route,
                "lead_source": lead_source,
                "estimator": estimator,
                "lead_status": stored.status,
                "follow_up_1": follow_up_1,
                "follow_up_2": follow_up_2,
                "team": team,
                "total_contract": total_contract,
                "net_contract": stored.contract_amount_net,
                "materials": stored.budgets.materials,
                "subcontractors": stored.budgets.subcontractors,
                "profit_margin": profit_margin,
                "contract_amount_net": stored.contract_amount_net,
                "budgets": stored.budgets.model_dump(),
            }
        )

    return {
        "imported_count": imported_count,
        "skipped_count": skipped_count,
        "total_contract_value": round(total_contract_value, 2),
        "jobs": jobs,
    }


def _collect_folder_files(
    folder: Path,
    *,
    root: Path,
    photo_files: list[str],
    document_files: list[str],
    visited_dirs: set[Path],
) -> None:
    resolved_dir = folder.resolve()
    if not resolved_dir.is_relative_to(root):
        return
    if resolved_dir in visited_dirs:
        return
    visited_dirs.add(resolved_dir)

    for entry in sorted(resolved_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith(".") or entry.name in _IGNORED_FOLDER_NAMES:
            continue
        resolved_entry = entry.resolve()
        if not resolved_entry.is_relative_to(root) or not resolved_entry.is_relative_to(resolved_dir):
            continue
        if resolved_entry.is_dir():
            _collect_folder_files(
                resolved_entry,
                root=root,
                photo_files=photo_files,
                document_files=document_files,
                visited_dirs=visited_dirs,
            )
        elif resolved_entry.is_file():
            ext = resolved_entry.suffix.lower()
            rel_path = resolved_entry.relative_to(root).as_posix()
            if ext in PHOTO_EXTENSIONS:
                photo_files.append(rel_path)
            elif ext in DOCUMENT_EXTENSIONS:
                document_files.append(rel_path)


def scan_address_archive(root_dir: str | Path) -> list[dict[str, Any]]:
    """Safely scan a local export of Christine's per-address iCloud Drive job folders.

    Enforces strict path containment with ``Path.is_relative_to`` so symlinks or nested paths
    resolving outside ``root_dir`` are never followed or returned.

    Returns a deterministically sorted list of dicts, each containing:
    ``address_key``, ``street_address``, ``photo_files``, and ``document_files``.
    """
    root = Path(root_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Address archive root does not exist or is not a directory: {root_dir}")

    results: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith(".") or entry.name in _IGNORED_FOLDER_NAMES:
            continue
        resolved_entry = entry.resolve()
        if not resolved_entry.is_relative_to(root):
            continue
        if not resolved_entry.is_dir():
            continue

        photo_files: list[str] = []
        document_files: list[str] = []
        _collect_folder_files(
            resolved_entry,
            root=root,
            photo_files=photo_files,
            document_files=document_files,
            visited_dirs=set(),
        )

        street_address = entry.name.strip()
        results.append(
            {
                "address_key": address_key(street_address),
                "street_address": street_address,
                "photo_files": sorted(photo_files, key=lambda s: (s.lower(), s)),
                "document_files": sorted(document_files, key=lambda s: (s.lower(), s)),
            }
        )

    results.sort(key=lambda item: (item["address_key"], item["street_address"].lower()))
    return results


__all__ = [
    "DOCUMENT_EXTENSIONS",
    "PHOTO_EXTENSIONS",
    "import_lead_tracker_csv",
    "parse_money",
    "scan_address_archive",
]
