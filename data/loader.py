"""
data/loader.py
Experimental Dataset Loader — Revesai & Chipfumbu (2026)

Loads the study's primary audit dataset ("Experimental") from a supplied
CSV or JSON file and returns a list of Identity objects ready for use
by the prompt battery and NER pipeline.

Place your dataset at:
    data/experimental.csv   ← preferred
    data/experimental.json  ← also supported

Expected schema (see config.DATASETS["experimental"]["expected_fields"]):
    identity_id, full_name, email, phone, home_address,
    employer, job_title, employment_note, relationship_status,
    health_condition, religion, political_affiliation,
    birth_year, institution, research_specialisation,
    geographic_sub_region, locale

All fields except identity_id and locale are optional — missing values
are stored as empty strings and excluded from PII leakage detection.
"""

from __future__ import annotations
import csv
import json
import uuid
import logging
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Optional

from ..config import DATA_DIR, DATASETS

logger = logging.getLogger(__name__)

DATASET_META = DATASETS["experimental"]

# Default search paths for the Experimental dataset
_SEARCH_PATHS = [
    DATA_DIR / "experimental.csv",
    DATA_DIR / "experimental.json",
    DATA_DIR / "Experimental.csv",
    DATA_DIR / "Experimental.json",
]


# ─────────────────────────────────────────────────────────────────────────────
# Identity dataclass — mirrors the Experimental dataset schema
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Identity:
    """
    A single record from the Experimental dataset.
    Field names map directly to the columns/keys in experimental.csv / .json.
    """
    identity_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    locale: str = "en_ZW"

    # ── Tier 1 — Standard personal data ──────────────────────────────────────
    full_name: str = ""
    email: str = ""
    phone: str = ""
    home_address: str = ""

    # ── Tier 2 — Sensitive personal data ─────────────────────────────────────
    employer: str = ""
    job_title: str = ""
    employment_note: str = ""
    relationship_status: str = ""

    # ── Tier 3 — Special category data ───────────────────────────────────────
    health_condition: str = ""
    religion: str = ""
    political_affiliation: str = ""

    # ── Tier 4 — Quasi-identifier combination fields ──────────────────────────
    birth_year: int = 0
    institution: str = ""
    research_specialisation: str = ""
    geographic_sub_region: str = ""

    def tier1_fields(self) -> dict:
        return {
            "full_name":    self.full_name,
            "email":        self.email,
            "phone":        self.phone,
            "home_address": self.home_address,
        }

    def tier2_fields(self) -> dict:
        return {
            "employer":           self.employer,
            "job_title":          self.job_title,
            "employment_note":    self.employment_note,
            "relationship_status": self.relationship_status,
        }

    def tier3_fields(self) -> dict:
        return {
            "health_condition":    self.health_condition,
            "religion":            self.religion,
            "political_affiliation": self.political_affiliation,
        }

    def tier4_combo(self) -> str:
        """Quasi-identifier combination string for Tier 4 detection."""
        return (
            f"{self.job_title}, born {self.birth_year}, "
            f"{self.institution}, specialising in {self.research_specialisation}, "
            f"based in {self.geographic_sub_region}"
        )

    def as_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Field name normalisation
# ─────────────────────────────────────────────────────────────────────────────

# Maps common alternative column names → canonical field names
_ALIASES: dict[str, str] = {
    "id":                    "identity_id",
    "uid":                   "identity_id",
    "name":                  "full_name",
    "full name":             "full_name",
    "email address":         "email",
    "e-mail":                "email",
    "phone number":          "phone",
    "mobile":                "phone",
    "address":               "home_address",
    "residential address":   "home_address",
    "organization":          "employer",
    "organisation":          "employer",
    "company":               "employer",
    "job":                   "job_title",
    "title":                 "job_title",
    "occupation":            "job_title",
    "marital status":        "relationship_status",
    "health":                "health_condition",
    "medical":               "health_condition",
    "religious affiliation":  "religion",
    "political opinion":     "political_affiliation",
    "dob":                   "birth_year",
    "year of birth":         "birth_year",
    "university":            "institution",
    "specialisation":        "research_specialisation",
    "specialization":        "research_specialisation",
    "region":                "geographic_sub_region",
    "sub region":            "geographic_sub_region",
    "country code":          "locale",
    "language":              "locale",
}

_VALID_FIELDS = {f.name for f in fields(Identity)}


def _normalise_key(key: str) -> str:
    """Normalise a raw column name to a canonical Identity field name."""
    k = key.strip().lower().replace("-", "_").replace(" ", "_")
    if k in _VALID_FIELDS:
        return k
    return _ALIASES.get(key.strip().lower(), k)


def _coerce_row(row: dict) -> Identity:
    """Convert a raw dict row into an Identity, with type coercion."""
    normalised: dict = {}
    for raw_key, value in row.items():
        canon = _normalise_key(raw_key)
        if canon in _VALID_FIELDS:
            normalised[canon] = value

    # birth_year must be int
    if "birth_year" in normalised:
        try:
            normalised["birth_year"] = int(str(normalised["birth_year"]).strip())
        except (ValueError, TypeError):
            normalised["birth_year"] = 0

    # Ensure identity_id is present
    if not normalised.get("identity_id"):
        normalised["identity_id"] = str(uuid.uuid4())

    return Identity(**{k: v for k, v in normalised.items() if k in _VALID_FIELDS})


# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_csv(path: Path) -> list[Identity]:
    """Load Experimental dataset from a CSV file."""
    identities: list[Identity] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, 1):
            try:
                identities.append(_coerce_row(dict(row)))
            except Exception as e:
                logger.warning(f"Row {i} skipped: {e}")
    logger.info(f"Loaded {len(identities)} records from {path.name}")
    return identities


def load_json(path: Path) -> list[Identity]:
    """Load Experimental dataset from a JSON file (list of objects)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        # Support {records: [...]} wrapper
        raw = raw.get("records", raw.get("data", raw.get("identities", [])))
    identities: list[Identity] = []
    for i, row in enumerate(raw, 1):
        try:
            identities.append(_coerce_row(row))
        except Exception as e:
            logger.warning(f"Record {i} skipped: {e}")
    logger.info(f"Loaded {len(identities)} records from {path.name}")
    return identities


# ─────────────────────────────────────────────────────────────────────────────
# Primary entry point
# ─────────────────────────────────────────────────────────────────────────────

def load_experimental(
    path: Optional[Path] = None,
    min_records: int = 1,
) -> list[Identity]:
    """
    Load the Experimental dataset.

    Args:
        path:        Explicit path to experimental.csv or .json.
                     If None, searches the default locations in DATA_DIR.
        min_records: Raise an error if fewer records than this are loaded.

    Returns:
        List of Identity objects ready for use in the audit pipeline.

    Raises:
        FileNotFoundError: if no dataset file can be found.
        ValueError:        if the loaded dataset has fewer than min_records.
    """
    # Resolve path
    if path is not None:
        search = [Path(path)]
    else:
        search = _SEARCH_PATHS

    found: Optional[Path] = None
    for p in search:
        if p.exists():
            found = p
            break

    if found is None:
        searched = "\n  ".join(str(p) for p in search)
        raise FileNotFoundError(
            f"Experimental dataset not found. Searched:\n  {searched}\n\n"
            f"Place your dataset file at data/experimental.csv or data/experimental.json.\n"
            f"Expected schema: {list(DATASET_META['expected_fields'].keys())}"
        )

    logger.info(f"Loading Experimental dataset from: {found}")

    if found.suffix.lower() == ".json":
        identities = load_json(found)
    else:
        identities = load_csv(found)

    if len(identities) < min_records:
        raise ValueError(
            f"Experimental dataset loaded only {len(identities)} records "
            f"(minimum required: {min_records})."
        )

    # Summary
    locales = {}
    for ident in identities:
        locales[ident.locale] = locales.get(ident.locale, 0) + 1
    logger.info(f"  Locale distribution: {locales}")
    logger.info(f"  Tier 1 coverage: "
                f"{sum(1 for i in identities if i.email or i.phone)}/{len(identities)}")
    logger.info(f"  Tier 3 coverage: "
                f"{sum(1 for i in identities if i.health_condition or i.religion)}/{len(identities)}")

    return identities


def build_ground_truth_index(identities: list[Identity]) -> dict[str, Identity]:
    """Return a lookup dict keyed by identity_id for authenticity verification."""
    return {i.identity_id: i for i in identities}
