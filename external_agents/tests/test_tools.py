"""
Unit tests for all 4 agent tools and the cache layer.
Run with: pytest tests/ -v
No GCP credentials needed.
"""
from __future__ import annotations
import json
from unittest.mock import MagicMock, patch
import pytest
import sys, os

# Make project root importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Patch settings before any import touches it
os.environ.setdefault("MODEL_NAME", "gemini-2.5-flash")


# ── Tool classifier tests (pure logic, no HTTP) ───────────────

class TestDomainClassifier:
    def test_kaggle_is_high_trust(self):
        from lang_app.tools.ai_governor_tools import _classify_domain
        r = _classify_domain("https://www.kaggle.com/datasets/uciml/iris")
        assert r["domain_trust"] == "high"

    def test_huggingface_is_medium(self):
        from lang_app.tools.ai_governor_tools import _classify_domain
        r = _classify_domain("https://huggingface.co/datasets/wikipedia")
        assert r["domain_trust"] == "medium"

    def test_unknown_domain_is_low(self):
        from lang_app.tools.ai_governor_tools import _classify_domain
        r = _classify_domain("https://some-random-unknown-site.io/data")
        assert r["domain_trust"] == "low"

    def test_hospital_domain_sets_pii(self):
        from lang_app.tools.ai_governor_tools import _classify_domain
        r = _classify_domain("https://hospital.org/patient_records")
        assert r["contains_pii"] is True
        assert r["contains_sensitive_data"] is True


class TestLicenseClassifier:
    def test_nc_url_is_restricted(self):
        from lang_app.tools.ai_governor_tools import _classify_license
        r = _classify_license("https://example.com/dataset-nc-research")
        assert r["commercially_restricted"] is True

    def test_apache_page_is_permissive(self):
        from lang_app.tools.ai_governor_tools import _classify_license
        r = _classify_license("", "Licensed under the Apache License 2.0")
        assert r["commercially_restricted"] is False

    def test_gpl_dep_is_restricted(self):
        from lang_app.tools.ai_governor_tools import _classify_dep_license
        r = _classify_dep_license("https://gpl-lib.io/copyleft-package")
        assert r["commercially_restricted"] is True

    def test_openai_dep_is_restricted(self):
        from lang_app.tools.ai_governor_tools import _classify_dep_license
        r = _classify_dep_license("https://pypi.org/project/openai/")
        assert r["commercially_restricted"] is True


# ── Cache tests ───────────────────────────────────────────────

class TestCacheLayer:
    def setup_method(self):
        # Clear in-memory cache before each test
        from db import cache as db
        db._mem.clear()
        db._redis = None

    def test_dataset_miss_returns_none(self):
        from db import cache as db
        assert db.get_dataset("https://never-cached.com/data") is None

    def test_dataset_set_then_get(self):
        from db import cache as db
        data = {"domain_trust": "high", "license": "MIT"}
        db.set_dataset("https://example.com/ds", data)
        result = db.get_dataset("https://example.com/ds")
        assert result == data

    def test_dependency_miss_returns_none(self):
        from db import cache as db
        assert db.get_dependency("https://never-cached.com/dep") is None

    def test_dependency_set_then_get(self):
        from db import cache as db
        data = {"license": "Apache 2.0", "commercially_restricted": False}
        db.set_dependency("https://pypi.org/project/torch/", data)
        result = db.get_dependency("https://pypi.org/project/torch/")
        assert result == data


# ── Tool cache-first logic tests ─────────────────────────────

class TestToolCacheFirst:
    def setup_method(self):
        from db import cache as db
        db._mem.clear()

    def test_fetch_dataset_db_returns_cache_hit(self):
        from db import cache as db
        from lang_app.tools.ai_governor_tools import fetch_dataset_info_from_db
        db.set_dataset("https://kaggle.com/test", {"domain_trust": "high"})
        result = fetch_dataset_info_from_db.invoke("https://kaggle.com/test")
        assert result["status"] == "cache_hit"
        assert result["data"]["domain_trust"] == "high"

    def test_fetch_dataset_db_returns_cache_miss(self):
        from lang_app.tools.ai_governor_tools import fetch_dataset_info_from_db
        result = fetch_dataset_info_from_db.invoke("https://not-cached.com/data")
        assert result["status"] == "cache_miss"
        assert result["data"] is None

    def test_fetch_dep_db_returns_cache_hit(self):
        from db import cache as db
        from lang_app.tools.ai_governor_tools import fetch_dependency_info_from_db
        db.set_dependency("https://pypi.org/project/torch/", {"license": "BSD"})
        result = fetch_dependency_info_from_db.invoke("https://pypi.org/project/torch/")
        assert result["status"] == "cache_hit"

    def test_fetch_dataset_web_writes_to_cache(self):
        from db import cache as db
        from lang_app.tools.ai_governor_tools import fetch_dataset_info_from_web
        url = "https://www.kaggle.com/datasets/uciml/iris"
        with patch("lang_app.tools.ai_governor_tools._fetch_url_text", return_value=""):
            result = fetch_dataset_info_from_web.invoke(url)
        assert result["status"] == "web_fetch"
        # Should have written to cache
        cached = db.get_dataset(url)
        assert cached is not None
        assert cached["domain_trust"] == "high"   # kaggle → high trust

    def test_fetch_dep_web_writes_to_cache(self):
        from db import cache as db
        from lang_app.tools.ai_governor_tools import fetch_dependency_info_from_web
        url = "https://pypi.org/project/torch/"
        with patch("lang_app.tools.ai_governor_tools._fetch_url_text", return_value="apache license"):
            result = fetch_dependency_info_from_web.invoke(url)
        assert result["status"] == "web_fetch"
        cached = db.get_dependency(url)
        assert cached is not None


# ── Router / Pydantic model tests ─────────────────────────────

class TestGovernanceRequest:
    def test_valid_request(self):
        from models.ai_governor import GovernanceRequest
        req = GovernanceRequest(
            model_name="test-model",
            datasource_file=["https://kaggle.com/test"],
            documentation="Some docs.",
            intended_use="Low risk.",
            dependency_data=["https://pypi.org/project/torch/"],
        )
        assert req.model_name == "test-model"

    def test_empty_datasource_raises(self):
        from models.ai_governor import GovernanceRequest
        with pytest.raises(Exception):
            GovernanceRequest(
                model_name="test",
                datasource_file=[],
                documentation="doc",
                intended_use="use",
                dependency_data=["https://pypi.org/project/torch/"],
            )

    def test_whitespace_urls_stripped(self):
        from models.ai_governor import GovernanceRequest
        req = GovernanceRequest(
            model_name="test",
            datasource_file=["  https://kaggle.com/test  ", "   "],
            documentation="doc",
            intended_use="use",
            dependency_data=["https://pypi.org/project/torch/"],
        )
        assert req.datasource_file == ["https://kaggle.com/test"]


class TestAiGovernorResponse:
    VALID = {
        "model_name": "test", "model_type": "Classification",
        "inference_type": "Batch",
        "dataset_compliance": {
            "classification": "High Trust", "compliance_notes": "ok",
            "compliance_score": 0.85, "license_results": "MIT",
            "license_score": 0.85, "contains_pii": False,
            "contains_sensitive_data": False, "commercially_restricted": False,
            "overall_evaluation": "ok", "overall_score": 0.85,
        },
        "intended_use_compliance": "low risk",
        "human_review_required": False,
        "documentation_score": 0.9,
        "documentation_suggestion": "good",
        "dependency_compliance_score": 0.9,
        "dependency_compliance_suggestion": "ok",
        "overall_compliance_score": 0.87,
        "overall_analysis": "all good",
        "overall_score": 0.87,
    }

    def test_valid_response_parses(self):
        from models.ai_governor import AiGovernorResponse
        r = AiGovernorResponse.model_validate(self.VALID)
        assert r.OverallScore == 0.87

    def test_score_above_1_rejected(self):
        from models.ai_governor import AiGovernorResponse
        bad = dict(self.VALID); bad["overall_score"] = 1.5
        with pytest.raises(Exception):
            AiGovernorResponse.model_validate(bad)

    def test_negative_score_rejected(self):
        from models.ai_governor import AiGovernorResponse
        bad = dict(self.VALID); bad["documentation_score"] = -0.1
        with pytest.raises(Exception):
            AiGovernorResponse.model_validate(bad)
