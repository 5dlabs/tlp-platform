"""Stub external adapters for Jobber and estimator calendar availability.

Live OAuth credentials and external API calls remain gated until separately approved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from tlp_core.models import AvailabilitySlot, JobStatusSummary


@dataclass(frozen=True)
class JobRecord:
    summary: JobStatusSummary
    customer_phone_e164: str


class JobberAdapter(Protocol):
    def lookup_job(self, job_reference: str) -> JobRecord | None:
        ...


class CalendarAdapter(Protocol):
    def get_availability(self, date_hint: str | None = None) -> list[AvailabilitySlot]:
        ...


class StubJobberAdapter:
    """Deterministic in-memory Jobber stub for unit tests and local development."""

    def __init__(self, jobs: dict[str, JobRecord] | None = None) -> None:
        self._jobs: dict[str, JobRecord] = jobs or {
            "TLP-1042": JobRecord(
                summary=JobStatusSummary(
                    job_reference="TLP-1042",
                    status="scheduled",
                    scheduled_window="Thursday 09:00-12:00",
                    next_step="Brick chimney repointing crew arrives Thursday morning.",
                ),
                customer_phone_e164="+14165550123",
            ),
            "TLP-1088": JobRecord(
                summary=JobStatusSummary(
                    job_reference="TLP-1088",
                    status="awaiting_quote_approval",
                    scheduled_window=None,
                    next_step="Estimate sent by email; office will schedule once approved.",
                ),
                customer_phone_e164="+14165550144",
            ),
        }

    def lookup_job(self, job_reference: str) -> JobRecord | None:
        key = job_reference.strip().upper()
        return self._jobs.get(key)


class StubCalendarAdapter:
    """Deterministic estimator availability stub for unit tests and local development."""

    def __init__(self, slots: list[AvailabilitySlot] | None = None) -> None:
        self._slots: list[AvailabilitySlot] = slots or [
            AvailabilitySlot(date="2026-05-05", window="09:00-11:00", estimator="David"),
            AvailabilitySlot(date="2026-05-05", window="13:30-15:30", estimator="David"),
            AvailabilitySlot(date="2026-05-06", window="10:00-12:00", estimator="David"),
        ]

    def get_availability(self, date_hint: str | None = None) -> list[AvailabilitySlot]:
        if not date_hint:
            return list(self._slots)
        needle = date_hint.strip()
        matched = [slot for slot in self._slots if needle in slot.date]
        return matched or list(self._slots)
