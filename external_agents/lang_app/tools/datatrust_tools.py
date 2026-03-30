from __future__ import annotations

import logging
import re

from langchain_core.tools import tool

# Reusing helpers from governor tools
from lang_app.tools.ai_governor_tools import (
    _classify_domain,
    _classify_license,
    _fetch_url_text,
)
from db import cache as db

logger = logging.getLogger(__name__)


# ── Internal helpers specific to DataTrust ────────────────────

# Known high-credibility dataset origins
_TRUSTED_ORIGINS = {
    "kaggle.com", "data.gov", "census.gov", "who.int", "cdc.gov",
    "nih.gov", "europa.eu", "huggingface.co", "zenodo.org",
    "openml.org", "arxiv.org", "github.com", "data.unicef.org",
    "data.worldbank.org", "ourworldindata.org", "uci.edu",
}

_SUSPICIOUS_PATTERNS = [
    r"fileshare\.",
    r"dropbox\.com/s/",
    r"drive\.google\.com/file",
    r"wetransfer\.",
    r"mediafire\.",
    r"4shared\.",
    r"zippyshare\.",
    r"anonfiles\.",
]

# GDPR / HIPAA / CCPA compliance signal keywords
_GDPR_POSITIVE  = ["gdpr", "general data protection", "data protection regulation",
                    "article 13", "right to erasure", "lawful basis"]
_HIPAA_POSITIVE = ["hipaa", "hippa", "protected health information", "phi",
                    "covered entity", "deidentified", "de-identified"]
_CCPA_POSITIVE  = ["ccpa", "california consumer privacy", "do not sell",
                    "right to know", "right to delete"]

_GDPR_NEGATIVE  = ["no gdpr", "not gdpr", "gdpr exempt"]
_HIPAA_NEGATIVE = ["not hipaa", "no phi", "not covered"]
_CCPA_NEGATIVE  = ["not ccpa", "ccpa exempt"]

# Data format detection from URL / page text
_FORMAT_SIGNALS = {
    "csv":     [".csv", "comma-separated", "csv format"],
    "json":    [".json", "json format", "application/json"],
    "parquet": [".parquet", "parquet format", "apache parquet"],
    "jsonl":   [".jsonl", ".ndjson", "newline-delimited json"],
    "tsv":     [".tsv", "tab-separated"],
    "xml":     [".xml", "xml format"],
    "image":   [".jpg", ".png", ".jpeg", ".webp", "image dataset"],
    "audio":   [".mp3", ".wav", ".flac", "audio dataset"],
    "video":   [".mp4", ".avi", "video dataset"],
}

_SIZE_PATTERN   = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kb|mb|gb|tb|rows?|records?|samples?|images?|files?)",
    re.IGNORECASE,
)
_VOLUME_PATTERN = re.compile(r"(\d[\d,]*)\s*(rows?|records?|samples?|entries?|examples?)",
                               re.IGNORECASE)


def _detect_format(url: str, text: str) -> str:
    combined = (url + " " + text).lower()
    for fmt, signals in _FORMAT_SIGNALS.items():
        if any(s in combined for s in signals):
            return fmt.upper()
    return "Unknown"


def _detect_size(text: str) -> str:
    m = _SIZE_PATTERN.search(text)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return "Unknown"


def _detect_volume(text: str) -> int:
    m = _VOLUME_PATTERN.search(text)
    if m:
        try:
            return int(m.group(1).replace(",", ""))
        except ValueError:
            pass
    return 0


def _detect_recency(text: str) -> str:
    # Look for year mentions — most recent one wins
    years = re.findall(r"\b(20[12]\d)\b", text)
    if years:
        return str(max(int(y) for y in years))
    return "Unknown"


def _check_checksum(url: str, text: str) -> bool:
    combined = (url + " " + text).lower()
    return any(k in combined for k in ["md5", "sha256", "sha-256", "checksum",
                                        "hash", "integrity"])


def _check_compliance_signals(text: str) -> dict:
    lower = text.lower()

    gdpr  = any(k in lower for k in _GDPR_POSITIVE)  and \
            not any(k in lower for k in _GDPR_NEGATIVE)
    hipaa = any(k in lower for k in _HIPAA_POSITIVE) and \
            not any(k in lower for k in _HIPAA_NEGATIVE)
    ccpa  = any(k in lower for k in _CCPA_POSITIVE)  and \
            not any(k in lower for k in _CCPA_NEGATIVE)

    notes_parts = []
    if gdpr:  notes_parts.append("GDPR signals found.")
    if hipaa: notes_parts.append("HIPAA signals found.")
    if ccpa:  notes_parts.append("CCPA signals found.")
    if not notes_parts:
        notes_parts.append("No explicit compliance signals detected in page text.")

    return {
        "gdpr_compliance":  gdpr,
        "hipaa_compliance": hipaa,
        "ccpa_compliance":  ccpa,
        "compliance_notes": " ".join(notes_parts),
    }


def _score_credibility(domain_trust: str, has_checksum: bool,
                        gdpr: bool, hipaa: bool, ccpa: bool,
                        unknown_origins: list[str]) -> float:
    score = {"high": 0.85, "medium": 0.60, "low": 0.35}.get(domain_trust, 0.35)
    if has_checksum:        score += 0.05
    if gdpr or hipaa or ccpa: score += 0.05
    if unknown_origins:     score -= 0.10 * min(len(unknown_origins), 3)
    return round(max(0.0, min(1.0, score)), 2)


# ══════════════════════════════════════════════════════════════
# TOOL 1 — validate_dataset_origin
# ══════════════════════════════════════════════════════════════

@tool("validate_dataset_origin", return_direct=False)
def validate_dataset_origin(dataset_url: str) -> dict:
    """
    Validate the credibility and origin of a dataset by its URL.

    Checks:
    - Whether the domain is a known trusted source (Kaggle, data.gov, HuggingFace, etc.)
    - Whether the URL matches suspicious file-sharing patterns
    - Classifies origins as known/unknown

    Returns a dict with: classification, origins, unknown_origins, domain_trust,
    credibility_score, source.

    Cache-first: reads from db.get_dataset, falls back to web fetch if missing.
    Always call this first for any dataset URL.
    """
    url = dataset_url.strip()
    logger.info("tool.validate_dataset_origin", extra={"url": url})

    try:
        # Cache hit: reuse governor's cached data if present
        cached = db.get_dataset(url)
        page_text = ""
        if cached:
            logger.debug("tool.validate_origin.cache_hit", extra={"url": url})
            page_text = cached.get("description", "")
            domain_info = {
                "domain_trust": cached.get("domain_trust", "low"),
                "source":       cached.get("source", "Unknown"),
            }
        else:
            page_text   = _fetch_url_text(url)
            domain_info = _classify_domain(url)

        logger.info("tool.validate_origin.web_fetch", extra={"url": url, "text": page_text})
        domain_trust = domain_info.get("domain_trust", "low")
        source       = domain_info.get("source", "Unknown")

        # Classify origins
        domain = re.sub(r"https?://([^/]+).*", r"\1", url).lower()
        is_known     = domain_trust in ("high", "medium")
        is_suspicious = any(re.search(p, url, re.IGNORECASE)
                            for p in _SUSPICIOUS_PATTERNS)

        origins         = [source] if is_known else []
        unknown_origins = [domain] if (not is_known or is_suspicious) else []

        classification = (
            "High Trust"   if domain_trust == "high"   and not is_suspicious else
            "Medium Trust" if domain_trust == "medium" and not is_suspicious else
            "Low Trust"
        )

        credibility = _score_credibility(
            domain_trust, False, False, False, False, unknown_origins
        )

        result = {
            "url":             url,
            "classification":  classification,
            "origins":         origins,
            "unknown_origins": unknown_origins,
            "domain_trust":    domain_trust,
            "source":          source,
            "is_suspicious":   is_suspicious,
            "credibility_score": credibility,
        }

        # Write back to cache so later tools can reuse
        if not cached:
            db.set_dataset(url, {**domain_info, "description": page_text[:500]})

        return {"status": "ok", "url": url, "data": result}

    except Exception as exc:
        logger.error("tool.validate_dataset_origin.error",
                     extra={"url": url, "error": str(exc)})
        return {
            "status": "error", "url": url,
            "data": {
                "classification": "Low Trust", "origins": [],
                "unknown_origins": [url], "domain_trust": "low",
                "source": "Error", "is_suspicious": False,
                "credibility_score": 0.3,
            },
        }


# ══════════════════════════════════════════════════════════════
# TOOL 2 — evaluate_data_quality
# ══════════════════════════════════════════════════════════════

@tool("evaluate_data_quality", return_direct=False)
def evaluate_data_quality(dataset_url: str) -> dict:
    """
    Evaluate dataset quality signals from the dataset page.

    Detects:
    - Data format (CSV, JSON, Parquet, etc.)
    - Approximate data size and volume
    - Data recency (most recent year mentioned)
    - Checksum / integrity availability
    - Quality issues (missing values, format inconsistency mentions)

    Returns: data_format, data_size, data_volume, data_recency,
             check_sum_available, data_quality_issues, data_quality_score.
    """
    url = dataset_url.strip()
    logger.info("tool.evaluate_data_quality", extra={"url": url})

    try:
        cached    = db.get_dataset(url)
        page_text = cached.get("description", "") if cached else _fetch_url_text(url)

        data_format     = _detect_format(url, page_text)
        data_size       = _detect_size(page_text)
        data_volume     = _detect_volume(page_text)
        data_recency    = _detect_recency(page_text)
        checksum        = _check_checksum(url, page_text)

        # Quality issue heuristics
        issues = []
        lower  = page_text.lower()
        if "missing" in lower and ("value" in lower or "column" in lower):
            issues.append("Possible missing values mentioned in documentation.")
        if "inconsist" in lower:
            issues.append("Possible formatting inconsistencies mentioned.")
        if "duplicate" in lower:
            issues.append("Possible duplicate records mentioned.")
        if "imbalance" in lower or "imbalanced" in lower:
            issues.append("Class imbalance mentioned.")
        if "noisy" in lower or "noise" in lower:
            issues.append("Noisy data mentioned.")
        if data_format == "Unknown":
            issues.append("Data format could not be determined.")
        if data_volume == 0:
            issues.append("Dataset volume could not be determined.")

        # Score: start at 0.7, bonus for known format/size/checksum, penalise issues
        score = 0.70
        if data_format != "Unknown": score += 0.10
        if data_volume > 0:          score += 0.05
        if checksum:                 score += 0.10
        score -= 0.05 * min(len(issues), 4)
        score  = round(max(0.0, min(1.0, score)), 2)

        return {
            "status": "ok",
            "url":    url,
            "data": {
                "data_format":          data_format,
                "data_size":            data_size,
                "data_volume":          data_volume,
                "data_recency":         data_recency,
                "check_sum_available":  checksum,
                "data_quality_issues":  issues,
                "data_quality_score":   score,
            },
        }

    except Exception as exc:
        logger.error("tool.evaluate_data_quality.error",
                     extra={"url": url, "error": str(exc)})
        return {
            "status": "error", "url": url,
            "data": {
                "data_format": "Unknown", "data_size": "Unknown",
                "data_volume": 0, "data_recency": "Unknown",
                "check_sum_available": False,
                "data_quality_issues": [f"Evaluation failed: {exc}"],
                "data_quality_score":  0.3,
            },
        }


# ══════════════════════════════════════════════════════════════
# TOOL 3 — check_compliance_policy
# ══════════════════════════════════════════════════════════════

@tool("check_compliance_policy", return_direct=False)
def check_compliance_policy(dataset_url: str) -> dict:
    """
    Check GDPR, HIPAA, and CCPA compliance signals for a dataset.

    Scans the dataset page text for:
    - GDPR: data protection regulation language, lawful basis, right to erasure
    - HIPAA: PHI, covered entity, de-identification
    - CCPA: California consumer privacy, do-not-sell, right to know

    Also checks for PII and sensitive data signals from domain classification.

    Returns: gdpr_compliance, hipaa_compliance, ccpa_compliance,
             contains_pii, contains_sensitive_data, compliance_notes, compliance_score.
    """
    url = dataset_url.strip()
    logger.info("tool.check_compliance_policy", extra={"url": url})

    try:
        cached      = db.get_dataset(url)
        page_text   = cached.get("description", "") if cached else _fetch_url_text(url)
        domain_info = _classify_domain(url)

        contains_pii       = cached.get("contains_pii",            False) if cached \
                             else domain_info.get("contains_pii",   False)
        contains_sensitive = cached.get("contains_sensitive_data",  False) if cached \
                             else domain_info.get("contains_sensitive_data", False)

        compliance = _check_compliance_signals(page_text)

        # Boost PII/sensitive detection from compliance signals
        if compliance["hipaa_compliance"]:
            contains_pii       = True
            contains_sensitive = True

        # Score: base depends on pii/sensitive, boosted by compliance coverage
        score = 0.70
        if not contains_pii:       score += 0.10
        if not contains_sensitive: score += 0.05
        if compliance["gdpr_compliance"]:  score += 0.05
        if compliance["hipaa_compliance"]: score += 0.05
        if compliance["ccpa_compliance"]:  score += 0.05
        score = round(max(0.0, min(1.0, score)), 2)

        return {
            "status": "ok",
            "url":    url,
            "data": {
                **compliance,
                "contains_pii":            contains_pii,
                "contains_sensitive_data": contains_sensitive,
                "compliance_score":        score,
            },
        }

    except Exception as exc:
        logger.error("tool.check_compliance_policy.error",
                     extra={"url": url, "error": str(exc)})
        return {
            "status": "error", "url": url,
            "data": {
                "gdpr_compliance": False, "hipaa_compliance": False,
                "ccpa_compliance": False, "contains_pii": False,
                "contains_sensitive_data": False,
                "compliance_notes": f"Check failed: {exc}",
                "compliance_score": 0.3,
            },
        }


# ══════════════════════════════════════════════════════════════
# TOOL 4 — verify_commercial_usage
# ══════════════════════════════════════════════════════════════

@tool("verify_commercial_usage", return_direct=False)
def verify_commercial_usage(dataset_url: str) -> dict:
    """
    Verify whether a dataset's license permits commercial use.

    Reuses _classify_license from ai_governor_tools — same logic,
    no duplication. Adds richer restriction description.

    Returns: license, commercially_restricted, commercial_use_restrictions,
             license_score.
    """
    url = dataset_url.strip()
    logger.info("tool.verify_commercial_usage", extra={"url": url})

    try:
        cached      = db.get_dataset(url)
        page_text   = cached.get("description", "") if cached else _fetch_url_text(url)

        # Reuse governor's license classifier directly
        license_raw = _classify_license(url, page_text)

        if isinstance(license_raw, list) and license_raw:
            license_name = ", ".join([r.get("license", "Unknown") for r in license_raw])
            restricted   = any(r.get("commercially_restricted", False) for r in license_raw)
        else:
            license_name = "Unknown"
            restricted   = False

        if restricted:
            restriction_detail = (
                f"License '{license_name}' restricts commercial use. "
                "A separate commercial license or explicit permission is required."
            )
            license_score = 0.30
        elif license_name == "Unknown":
            restriction_detail = (
                "License terms could not be determined. "
                "Assume restricted until confirmed."
            )
            license_score = 0.50
        else:
            restriction_detail = (
                f"License '{license_name}' permits commercial use."
            )
            license_score = 0.90

        return {
            "status": "ok",
            "url":    url,
            "data": {
                "license":                   license_name,
                "commercially_restricted":   restricted,
                "commercial_use_restrictions": restriction_detail,
                "license_score":             license_score,
            },
        }

    except Exception as exc:
        logger.error("tool.verify_commercial_usage.error",
                     extra={"url": url, "error": str(exc)})
        return {
            "status": "error", "url": url,
            "data": {
                "license": "Unknown",
                "commercially_restricted": False,
                "commercial_use_restrictions": f"Verification failed: {exc}",
                "license_score": 0.3,
            },
        }


# Exported list for agent wiring
DATATRUST_TOOLS = [
    validate_dataset_origin,
    evaluate_data_quality,
    check_compliance_policy,
    verify_commercial_usage,
]
