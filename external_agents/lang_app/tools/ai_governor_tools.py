from __future__ import annotations
import logging
from datetime import datetime, timezone
import httpx
from langchain_core.tools import tool
from db import cache as db
import os
import json
from langchain_google_vertexai import VertexAIEmbeddings
import vertexai
from google.cloud import storage

logger = logging.getLogger(__name__)
_HTTP_TIMEOUT = httpx.Timeout(10.0, connect=5.0)

if os.getenv("GOOGLE_APPLICATION_CREDENTIALS") and os.getenv("PROJECT_ID") and  os.getenv("REGION") and os.getenv("ENDPOINT_ID") and os.getenv("INDEX_ID") and os.getenv("BUCKET_NAME"):
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    PROJECT_ID   = os.getenv("PROJECT_ID")
    REGION       = os.getenv("REGION")
    ENDPOINT_ID  = os.getenv("ENDPOINT_ID")
    INDEX_ID     = os.getenv("INDEX_ID")
    BUCKET_NAME  = os.getenv("BUCKET_NAME")
    DEPLOYED_INDEX_ID = os.getenv("DEPLOYED_INDEX_ID")
    vertexai.init(project=PROJECT_ID, location=REGION)

    embeddings = VertexAIEmbeddings(
    model_name="text-embedding-004",
    project=PROJECT_ID,
    location=REGION
    )
else:
    raise EnvironmentError("All GCP environment variables must be set.")

def load_metadata_from_gcs() -> dict:
    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)
    blob = bucket.blob("metadata/policies_text.json")
    content = blob.download_as_text()

    metadata = {}
    for line in content.strip().split("\n"):
        record = json.loads(line)
        metadata[record["id"]] = {
            "text":   record["text"],
            "source": record["source"]
        }
    print(f"Loaded {len(metadata)} metadata records from GCS")
    return metadata

LICENSE_METADATA = {
    "gpl_v3":   {"license": "GPL v3",    "commercially_restricted": True},
    "agpl_v3":  {"license": "AGPL v3",   "commercially_restricted": True},
    "apache_2": {"license": "Apache 2.0","commercially_restricted": False},
    "mit":      {"license": "MIT",       "commercially_restricted": False},
    "gdpr":     {"license": "GDPR",      "commercially_restricted": None},
    "hipaa":    {"license": "HIPAA",     "commercially_restricted": None},
    "ccpa":     {"license": "CCPA",      "commercially_restricted": None},
    "ai_act":   {"license": "EU AI Act", "commercially_restricted": None},
}

METADATA_STORE = load_metadata_from_gcs()

def query_vector_search(question: str, top_k: int = 3):
    from google.cloud import aiplatform
    endpoint = aiplatform.MatchingEngineIndexEndpoint(
        index_endpoint_name=f"projects/{PROJECT_ID}/locations/{REGION}/indexEndpoints/{ENDPOINT_ID}"
    )

    query_embedding = embeddings.embed_query(question)

    response = endpoint.find_neighbors(
        deployed_index_id=DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=top_k
    )

    results = []
    ids = []
    for neighbor in response[0]:
        nid = neighbor.id
        ids.append(nid)
        if nid in METADATA_STORE:
            results.append({
                "id":     nid,
                "text":   METADATA_STORE[nid]["text"],
                "source": METADATA_STORE[nid]["source"]
            })
        else:
            print(f"  Warning: {nid} not in metadata store")

    return ids, results

def resolve_metadata(neighbor_ids: list[str], docs: list = None):
    all_matches = []
    for i, nid in enumerate(neighbor_ids):
        prefix = nid.rsplit("-", 1)[0]
        if prefix in LICENSE_METADATA:
            all_matches.append({
                "license": LICENSE_METADATA[prefix]["license"],
                "commercially_restricted": LICENSE_METADATA[prefix]["commercially_restricted"],
            })

    if not all_matches:
        return {
            "license": "Unknown",
            "commercially_restricted": False
        }

    return all_matches


def _classify_license(url: str, page_text: str = "") -> dict:
    query = f"License terms and commercial use restrictions for: {url}"
    if page_text:
        query += f". License text excerpt: {page_text[:300]}"
    try:
        neighbor_ids, docs = query_vector_search(query, top_k=3)
        result = resolve_metadata(neighbor_ids, docs)
        for r in result:
            r["source"] = "vector_search"
        return result
    except Exception as e:
        print(f"Vector search failed: {e}")
        return {"commercially_restricted": False, "license": "Unknown", "source": "keyword"}


def _classify_dep_license(url: str, page_text: str = "") -> dict:
    query = f"Dependency license compatibility and copyleft restrictions for: {url}"
    if page_text:
        query += f". License text excerpt: {page_text[:300]}"
    try:
        neighbor_ids, docs = query_vector_search(query, top_k=3)
        result = resolve_metadata(neighbor_ids, docs)
        for r in result:
            r["source"] = "vector_search"
        return result
    except Exception as e:
        print(f"Vector search failed: {e}")
        return {"license": "Unknown", "commercially_restricted": False}
    
    
def _classify_domain(url: str) -> dict:
    u = url.lower()
    if any(d in u for d in ["kaggle.com", "data.gov", "census.gov",
                              "who.int", "cdc.gov", "nih.gov", "europa.eu"]):
        return {"domain_trust": "high", "source": "Trusted government / institutional"}
    if any(d in u for d in ["huggingface.co", "github.com", "zenodo.org",
                              "arxiv.org", "openml.org"]):
        return {"domain_trust": "medium", "source": "Academic / open-source"}
    if any(k in u for k in ["medical", "health", "patient", "clinical", "hospital"]):
        return {"domain_trust": "medium", "source": "Medical / health domain",
                "contains_pii": True, "contains_sensitive_data": True}
    return {"domain_trust": "low", "source": "Unknown / unverified"}


def _fetch_url_text(url: str) -> str:
    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT, follow_redirects=True) as client:
            r = client.get(url, headers={"User-Agent": "AIRE-Agent/1.0"})
            r.raise_for_status()
            return r.text
    except Exception as exc:
        logger.warning("http.fetch_failed", extra={"url": url, "error": str(exc)})
        return ""

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@tool("fetch_dataset_info_from_db", return_direct=False)
def fetch_dataset_info_from_db(data_source_url: str) -> dict:
    """
    Check Redis / in-memory cache for dataset metadata by URL.
    Returns status=cache_hit with data, or status=cache_miss with data=null.
    ALWAYS call this BEFORE fetch_dataset_info_from_web.
    """
    url = data_source_url.strip()
    logger.info("tool.fetch_dataset_db", extra={"url": url})
    try:
        data = db.get_dataset(url)
        if data:
            return {"status": "cache_hit", "url": url, "data": data}
        return {"status": "cache_miss", "url": url, "data": None}
    except Exception as exc:
        logger.error("tool.fetch_dataset_db.error", extra={"error": str(exc)})
        return {"status": "error", "url": url, "data": None, "error": str(exc)}


@tool("fetch_dataset_info_from_web", return_direct=False)
def fetch_dataset_info_from_web(data_source_url: str) -> dict:
    """
    Fetch dataset metadata from the web.
    Only call this when fetch_dataset_info_from_db returns cache_miss.
    Performs HTTP fetch + heuristic trust/license analysis then caches result.
    """
    url = data_source_url.strip()
    logger.info("tool.fetch_dataset_web", extra={"url": url})
    try:
        page_text = _fetch_url_text(url)
        data: dict = {
            "source": "Unknown", "license": "Unknown",
            "contains_pii": False, "contains_sensitive_data": False,
            "domain_trust": "low", "commercially_restricted": False,
            "description": "Fetched from web.", "fetched_at": _now(),
        }
        data.update(_classify_domain(url))
        # result = _classify_license(url, page_text)
        # logger.info("tool.license_result", extra={"result": result})
        result = _classify_license(url, page_text)

        data["license_analysis"] = result

        if isinstance(result, list) and result:
            data["license"] = ", ".join([r["license"] for r in result])
            data["commercially_restricted"] = any(
                r.get("commercially_restricted") for r in result)
        # data.update(result)
        db.set_dataset(url, data)
        return {"status": "web_fetch", "url": url, "data": data}
    except Exception as exc:
        logger.error("tool.fetch_dataset_web.error", extra={"error": str(exc)})
        return {
            "status": "error", "url": url,
            "data": {
                "source": "Fetch failed", "license": "Unknown",
                "contains_pii": False, "contains_sensitive_data": False,
                "domain_trust": "low", "commercially_restricted": False,
                "description": f"Error: {exc}", "fetched_at": _now(),
            },
        }


@tool("fetch_dependency_info_from_db", return_direct=False)
def fetch_dependency_info_from_db(dependency_url: str) -> dict:
    """
    Check Redis / in-memory cache for dependency license metadata by URL.
    Returns status=cache_hit with data, or status=cache_miss with data=null.
    ALWAYS call this BEFORE fetch_dependency_info_from_web.
    """
    url = dependency_url.strip()
    logger.info("tool.fetch_dep_db", extra={"url": url})
    try:
        data = db.get_dependency(url)
        if data:
            return {"status": "cache_hit", "url": url, "data": data}
        return {"status": "cache_miss", "url": url, "data": None}
    except Exception as exc:
        logger.error("tool.fetch_dep_db.error", extra={"error": str(exc)})
        return {"status": "error", "url": url, "data": None, "error": str(exc)}


@tool("fetch_dependency_info_from_web", return_direct=False)
def fetch_dependency_info_from_web(dependency_url: str) -> dict:
    """
    Fetch dependency / library metadata from the web.
    Only call this when fetch_dependency_info_from_db returns cache_miss.
    Performs HTTP fetch + heuristic license analysis then caches result.
    """
    url = dependency_url.strip()
    logger.info("tool.fetch_dep_web", extra={"url": url})
    try:
        page_text = _fetch_url_text(url)
        data: dict = {
            "name": "Unknown", "license": "Unknown",
            "commercially_restricted": False,
            "known_vulnerabilities": [], "fetched_at": _now(),
        }
        result = _classify_dep_license(url, page_text)
        data["license_analysis"] = result

        if isinstance(result, list) and result:
            data["license"] = ", ".join([r["license"] for r in result])
            data["commercially_restricted"] = any(
                r.get("commercially_restricted") for r in result)
        # data.update(result)
        # data.update(_classify_dep_license(url, page_text))
        db.set_dependency(url, data)
        return {"status": "web_fetch", "url": url, "data": data}
    except Exception as exc:
        logger.error("tool.fetch_dep_web.error", extra={"error": str(exc)})
        return {
            "status": "error", "url": url,
            "data": {
                "name": "Unknown", "license": "Unknown",
                "commercially_restricted": False,
                "known_vulnerabilities": [],
                "fetched_at": _now(), "error": str(exc),
            },
        }


GOVERNOR_TOOLS = [
    fetch_dataset_info_from_db,
    fetch_dataset_info_from_web,
    fetch_dependency_info_from_db,
    fetch_dependency_info_from_web,
]
