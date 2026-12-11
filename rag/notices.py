"""Curated, versioned recruitment notices. No company rules are inferred by an LLM."""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
REGISTRY = "notice_registry.json"


def business_date(value=None):
    if isinstance(value, datetime):
        return value.astimezone(IST).date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value) if value else datetime.now(IST).date()


@dataclass(frozen=True)
class Notice:
    id: str
    drive_id: str
    company: str
    role: str
    version: int
    published_on: str
    effective_from: str
    deadline: str
    source: str
    criteria: dict
    source_sha256: str
    supersedes: str | None = None
    status: str = "open"

    @classmethod
    def parse(cls, item, kb_dir):
        notice = cls(**item)
        if type(notice.version) is not int or notice.version < 1:
            raise ValueError("Notice version must be a positive integer")
        if date.fromisoformat(notice.published_on) > date.fromisoformat(notice.effective_from):
            raise ValueError("A notice cannot take effect before publication")
        deadline = datetime.fromisoformat(notice.deadline)
        if deadline.tzinfo is None:
            raise ValueError("Notice deadlines must include a timezone")
        root = Path(kb_dir).resolve()
        path = (root / notice.source).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid or missing notice source: {notice.source}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != notice.source_sha256:
            raise ValueError(f"Notice source changed; review its curated rules: {notice.source}")
        if notice.status not in {"open", "withdrawn"}:
            raise ValueError("Notice status must be open or withdrawn")
        required = {"min_cgpa", "max_active_backlogs", "branches", "graduation_years",
                    "min_tenth_percentage", "min_twelfth_percentage", "max_gap_months"}
        if set(notice.criteria) != required:
            raise ValueError(f"Criteria must specify exactly {sorted(required)}")
        numeric = {"min_cgpa": (0, 10), "max_active_backlogs": (0, 100),
                   "min_tenth_percentage": (0, 100), "min_twelfth_percentage": (0, 100),
                   "max_gap_months": (0, 1200)}
        for key, (low, high) in numeric.items():
            value = notice.criteria[key]
            if value is not None and (type(value) not in (int, float) or not low <= value <= high):
                raise ValueError(f"Invalid criterion: {key}")
        for key in ("branches", "graduation_years"):
            value = notice.criteria[key]
            if value is not None and (not isinstance(value, list) or not value):
                raise ValueError(f"Invalid criterion: {key}")
        branches = notice.criteria["branches"]
        years = notice.criteria["graduation_years"]
        if branches is not None and any(not isinstance(v, str) or not v.strip() for v in branches):
            raise ValueError("Branches must be non-empty strings")
        if years is not None and any(type(v) is not int or not 1900 <= v <= 2200 for v in years):
            raise ValueError("Graduation years must be integers")
        for key in ("max_active_backlogs", "max_gap_months"):
            if notice.criteria[key] is not None and type(notice.criteria[key]) is not int:
                raise ValueError(f"{key} must be an integer or null")
        return notice


class NoticeCatalog:
    def __init__(self, kb_dir):
        self.kb_dir = Path(kb_dir)
        self.path = self.kb_dir / REGISTRY
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.exists() else ""
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"notices": []}
        self.notices = [Notice.parse(item, self.kb_dir) for item in data["notices"]]
        ids = {n.id for n in self.notices}
        if len(ids) != len(self.notices) or len({n.source for n in self.notices}) != len(self.notices):
            raise ValueError("Notice IDs and source paths must be unique")
        self.by_id = {n.id: n for n in self.notices}
        seen = set()
        for notice in self.notices:
            key = (notice.drive_id, notice.version)
            if key in seen:
                raise ValueError("Ambiguous notice versions")
            seen.add(key)
            if notice.supersedes:
                previous = self.by_id.get(notice.supersedes)
                if (previous is None or previous.drive_id != notice.drive_id
                        or previous.company != notice.company or previous.version >= notice.version
                        or previous.effective_from > notice.effective_from):
                    raise ValueError("Invalid superseded notice")

    def active(self, as_of=None):
        cutoff, grouped = business_date(as_of).isoformat(), {}
        for notice in self.notices:
            if notice.effective_from <= cutoff and notice.published_on <= cutoff:
                grouped.setdefault(notice.drive_id, []).append(notice)
        return sorted((max(group, key=lambda n: (n.effective_from, n.version))
                       for group in grouped.values()), key=lambda n: n.drive_id)

    def find(self, company, as_of=None):
        matches = [n for n in self.active(as_of)
                   if company.strip().casefold() in {n.company.casefold(), n.drive_id.casefold()}]
        if len(matches) != 1:
            raise ValueError("Choose a single company or drive from the notice list")
        return matches[0]

    def excluded_sources(self, as_of=None):
        active = {n.source for n in self.active(as_of)}
        return {n.source for n in self.notices} - active

    def selection(self, as_of=None):
        return {"registry_sha256": self.digest, "active_ids": [n.id for n in self.active(as_of)]}

    def describe(self, notice):
        return {"id": notice.id, "company": notice.company, "role": notice.role,
                "version": notice.version, "effective_from": notice.effective_from,
                "deadline": notice.deadline, "source": notice.source,
                "status": notice.status, "criteria": notice.criteria,
                "supersedes": notice.supersedes}
