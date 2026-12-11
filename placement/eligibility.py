"""Deterministic checks with pass/fail/unknown outcomes and missing-data handling."""
from datetime import datetime, time
import math

from rag.notices import IST, business_date

SPECS = (
    ("cgpa", "min_cgpa", "CGPA", "min", (0, 10)),
    ("active_backlogs", "max_active_backlogs", "Active backlogs", "max", (0, 100)),
    ("branch", "branches", "Branch", "in", None),
    ("graduation_year", "graduation_years", "Graduation year", "in", (1900, 2200)),
    ("tenth_percentage", "min_tenth_percentage", "Class 10 percentage", "min", (0, 100)),
    ("twelfth_percentage", "min_twelfth_percentage", "Class 12 percentage", "min", (0, 100)),
    ("gap_months", "max_gap_months", "Academic gap in months", "max", (0, 1200)),
)


def check_eligibility(student, notice, as_of=None, *, now=None):
    checks = []
    for field, rule_key, label, op, limits in SPECS:
        actual, expected = (student or {}).get(field), notice.criteria[rule_key]
        valid = actual is not None and expected is not None
        if valid and limits:
            valid = (type(actual) in (int, float) and math.isfinite(actual)
                     and limits[0] <= actual <= limits[1])
            if field in {"active_backlogs", "graduation_year", "gap_months"}:
                valid = valid and float(actual).is_integer()
        elif valid:
            valid = isinstance(actual, str) and bool(actual.strip())
        if not valid:
            status = "unknown"
        elif op == "min":
            status = "pass" if actual >= expected else "fail"
        elif op == "max":
            status = "pass" if actual <= expected else "fail"
        else:
            normalized = lambda v: v.strip().casefold() if isinstance(v, str) else v
            status = "pass" if normalized(actual) in [normalized(x) for x in expected] else "fail"
        requirement = (f"at least {expected}" if op == "min" else
                       f"at most {expected}" if op == "max" else f"one of {expected}")
        checks.append({"field": field, "label": label, "actual": actual,
                       "requirement": requirement, "status": status})
    states = {check["status"] for check in checks}
    outcome = "ineligible" if "fail" in states else "needs_review" if "unknown" in states else "eligible"
    if now is None:
        # A pinned date is interpreted as the beginning of that day in India.
        now = (datetime.combine(business_date(as_of), time.min, tzinfo=IST)
               if as_of is not None else datetime.now(IST))
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    application_open = notice.status == "open" and now <= datetime.fromisoformat(notice.deadline)
    return {"outcome": outcome, "application_open": application_open,
            "application_status": "open" if application_open else "closed",
            "checked_at": now.isoformat(), "student_id": (student or {}).get("student_id"),
            "notice_id": notice.id, "company": notice.company, "source": notice.source,
            "checks": checks, "scope": "Only the seven curated demo criteria; eligibility is not selection."}
