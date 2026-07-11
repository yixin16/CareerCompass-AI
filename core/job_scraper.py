"""Job discovery with verified page extraction and explicit data provenance."""

import json
import random
import re
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from config import INCLUDE_SYNTHETIC_JOBS, USER_AGENT
from utils.logger import logger


warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")

try:
    from ddgs import DDGS
    DDG_AVAILABLE = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        DDG_AVAILABLE = True
    except ImportError:
        DDG_AVAILABLE = False


class MultiSourceJobScraper:
    """Discover job URLs, then extract complete descriptions from their pages."""

    MIN_DESCRIPTION_CHARS = 300
    MIN_PARTIAL_SNIPPET_CHARS = 80
    REQUEST_TIMEOUT_SECONDS = 10
    RETRY_DELAY_SECONDS = 0.25

    def __init__(self, session: Optional[requests.Session] = None):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self._blocked_domains = {}
        self._fetch_stats = Counter()

    def _dork_search(
        self,
        site_domain: str,
        source_name: str,
        keywords: List[str],
        location: str,
    ) -> List[Dict]:
        """Discover candidate job URLs. Snippets are never treated as descriptions."""
        if not DDG_AVAILABLE:
            logger.warning("DuckDuckGo library missing. Please run: pip install ddgs")
            return []

        logger.info(f"  Searching {source_name} via DuckDuckGo...")
        candidates = []
        for keyword in keywords:
            try:
                query = f'site:{site_domain} "{keyword}" {location}'
                with DDGS() as ddgs:
                    results = list(ddgs.text(query, max_results=6))

                for result in results:
                    link = (result.get("href") or "").strip()
                    if not link or any(token in link.lower() for token in ("login", "signup", "category")):
                        continue
                    title = result.get("title", "Unknown Job")
                    candidates.append({
                        "title": title.split(" | ")[0].split(" - ")[0].strip(),
                        "company": "Unknown",
                        "location": location,
                        "search_snippet": result.get("body", ""),
                        "description": "",
                        "url": link,
                        "source": source_name,
                        "posted_date": "Unknown",
                        "description_source": "search_snippet_only",
                        "data_quality": "unverified",
                        "partial_reason": None,
                        "score_confidence": 0.0,
                        "score_capped": False,
                        "is_synthetic": False,
                    })
                time.sleep(random.uniform(0.25, 0.75))
            except Exception as exc:
                logger.warning(f"  {source_name} discovery failed for '{keyword}': {exc}")

        logger.info(f"    -> Discovered {len(candidates)} candidate URLs on {source_name}")
        return candidates

    @staticmethod
    def _iter_json_objects(value) -> Iterable[Dict]:
        if isinstance(value, dict):
            yield value
            for child in value.values():
                yield from MultiSourceJobScraper._iter_json_objects(child)
        elif isinstance(value, list):
            for child in value:
                yield from MultiSourceJobScraper._iter_json_objects(child)

    @staticmethod
    def _clean_html_text(value: str) -> str:
        if not value:
            return ""
        text = BeautifulSoup(value, "lxml").get_text(" ", strip=True)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _extract_job_posting(cls, soup: BeautifulSoup) -> Optional[Dict]:
        """Extract a schema.org JobPosting object from JSON-LD when available."""
        for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
            raw = script.string or script.get_text()
            if not raw.strip():
                continue
            try:
                payload = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue
            for obj in cls._iter_json_objects(payload):
                object_type = obj.get("@type", "")
                types = object_type if isinstance(object_type, list) else [object_type]
                if "JobPosting" in types:
                    return obj
        return None

    @staticmethod
    def _company_name(posting: Dict) -> str:
        organization = posting.get("hiringOrganization", {})
        if isinstance(organization, dict):
            return str(organization.get("name") or "Unknown")
        return str(organization or "Unknown")

    @staticmethod
    def _job_location(posting: Dict, fallback: str) -> str:
        location = posting.get("jobLocation")
        if isinstance(location, list):
            location = location[0] if location else None
        if isinstance(location, dict):
            address = location.get("address", location)
            if isinstance(address, dict):
                parts = [
                    address.get("addressLocality"),
                    address.get("addressRegion"),
                    address.get("addressCountry"),
                ]
                rendered = ", ".join(str(part) for part in parts if part)
                if rendered:
                    return rendered
        return fallback

    def _enrich_job(self, candidate: Dict) -> Optional[Dict]:
        """Return a verified page, a labelled partial snippet, or None for stale data."""
        domain = self._circuit_domain(candidate.get("url", ""))
        if domain in self._blocked_domains:
            status = self._blocked_domains[domain]
            self._fetch_stats["blocked"] += 1
            return self._make_partial(candidate, f"domain_circuit_open_after_http_{status}")

        response = None
        last_error = None
        for attempt in range(2):
            try:
                response = self.session.get(
                    candidate["url"],
                    timeout=self.REQUEST_TIMEOUT_SECONDS,
                    allow_redirects=True,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(self.RETRY_DELAY_SECONDS)
                    continue
                self._fetch_stats["failed"] += 1
                logger.debug(f"Job page request failed after retry for {candidate['url']}: {exc}")
                return self._make_partial(candidate, "request_failed_after_retry")
            except requests.RequestException as exc:
                self._fetch_stats["failed"] += 1
                logger.debug(f"Job page request failed for {candidate['url']}: {exc}")
                return self._make_partial(candidate, "request_failed")

            status = response.status_code
            if status in (403, 429):
                self._blocked_domains[domain] = status
                self._fetch_stats["blocked"] += 1
                logger.debug(f"Job page blocked with HTTP {status}: {candidate['url']}")
                return self._make_partial(candidate, f"http_{status}")
            if status == 404:
                self._fetch_stats["stale"] += 1
                logger.debug(f"Discarding stale HTTP 404 job URL: {candidate['url']}")
                return None
            if status >= 500:
                last_error = f"HTTP {status}"
                if attempt == 0:
                    time.sleep(self.RETRY_DELAY_SECONDS)
                    continue
                self._fetch_stats["failed"] += 1
                logger.debug(f"Job page returned {status} after retry: {candidate['url']}")
                return self._make_partial(candidate, f"http_{status}_after_retry")
            if status >= 400:
                self._fetch_stats["failed"] += 1
                logger.debug(f"Job page returned HTTP {status}: {candidate['url']}")
                return self._make_partial(candidate, f"http_{status}")
            break

        if response is None:
            self._fetch_stats["failed"] += 1
            logger.debug(f"Job page produced no response for {candidate['url']}: {last_error}")
            return self._make_partial(candidate, "no_response")

        soup = BeautifulSoup(response.text, "lxml")
        posting = self._extract_job_posting(soup)
        if not posting:
            return self._make_partial(candidate, "missing_schema_org_job_posting")

        description = self._clean_html_text(str(posting.get("description", "")))
        title = str(posting.get("title") or candidate["title"])
        company = self._company_name(posting)
        location = self._job_location(posting, candidate["location"])
        posted_date = str(posting.get("datePosted") or "Unknown")
        description_source = "schema_org_job_posting"

        lowered = description.lower()
        blocked_markers = ("sign in to continue", "access denied", "enable javascript")
        if len(description) < self.MIN_DESCRIPTION_CHARS or any(marker in lowered for marker in blocked_markers):
            return self._make_partial(candidate, "incomplete_job_page")

        enriched = dict(candidate)
        enriched.update({
            "title": title,
            "company": company,
            "location": location,
            "description": description,
            "url": response.url,
            "posted_date": posted_date,
            "description_source": description_source,
            "data_quality": "verified_job_page",
            "partial_reason": None,
            "score_confidence": 1.0,
            "score_capped": False,
            "is_synthetic": False,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        })
        return enriched

    @staticmethod
    def _circuit_domain(url: str) -> str:
        """Group regional LinkedIn/Indeed hosts under one per-run circuit."""
        hostname = (urlparse(url).hostname or "").lower()
        for shared_domain in ("linkedin.com", "indeed.com"):
            if hostname == shared_domain or hostname.endswith(f".{shared_domain}"):
                return shared_domain
        return hostname

    def _make_partial(self, candidate: Dict, reason: str) -> Optional[Dict]:
        """Convert a usable search snippet into an explicitly partial job record."""
        snippet = re.sub(r"\s+", " ", candidate.get("search_snippet", "")).strip()
        if len(snippet) < self.MIN_PARTIAL_SNIPPET_CHARS:
            self._fetch_stats["failed"] += 1
            logger.debug(
                f"Discarding candidate with unusable snippet ({len(snippet)} chars): "
                f"{candidate.get('url', '')}"
            )
            return None

        partial = dict(candidate)
        partial.update({
            "description": snippet,
            "description_source": "search_snippet",
            "data_quality": "search_snippet_partial",
            "partial_reason": reason,
            "score_confidence": 0.5,
            "score_capped": False,
            "is_synthetic": False,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        })
        return partial

    def search_jobstreet_via_dork(self, keywords: List[str], location: str) -> List[Dict]:
        return self._dork_search("jobstreet.com.my", "JobStreet", keywords, location)

    def search_indeed_via_dork(self, keywords: List[str], location: str) -> List[Dict]:
        return self._dork_search("malaysia.indeed.com", "Indeed", keywords, location)

    def search_linkedin_via_dork(self, keywords: List[str], location: str) -> List[Dict]:
        return self._dork_search("linkedin.com/jobs/view", "LinkedIn", keywords, location)

    def search_glassdoor_via_dork(self, keywords: List[str], location: str) -> List[Dict]:
        return self._dork_search("glassdoor.com", "Glassdoor", keywords, location)

    @staticmethod
    def _template_key(keyword: str) -> str:
        normalized = keyword.lower()
        if "machine learning" in normalized or "ai " in normalized or normalized.startswith("ai"):
            return "machine_learning"
        if "python" in normalized or "developer" in normalized:
            return "python_developer"
        if "data" in normalized:
            return "data_scientist"
        return "general_tech"

    def generate_synthetic_jobs(self, keywords: List[str], location: str) -> List[Dict]:
        """Generate unmistakably labelled demo data when verified pages are unavailable."""
        logger.warning("No verified job pages found; generating clearly labelled demo jobs.")
        from data.job_templates import get_job_templates

        templates = get_job_templates()
        jobs = []
        for keyword in keywords:
            template = templates.get(self._template_key(keyword), templates["general_tech"])
            jobs.append({
                "title": f"DEMO: {keyword.title()}",
                "company": "Synthetic Example (Not a Real Employer)",
                "location": location,
                "description": " ".join(template.get("requirements", [])),
                "url": "",
                "source": "Synthetic Demo Data",
                "posted_date": "Not applicable",
                "description_source": "synthetic_template",
                "data_quality": "synthetic_demo",
                "partial_reason": None,
                "score_confidence": 0.0,
                "score_capped": False,
                "is_synthetic": True,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            })
        return jobs

    def search_all_sources(
        self,
        keywords: List[str],
        location: str = "Malaysia",
        max_jobs: int = 30,
    ) -> List[Dict]:
        """Return verified jobs first, then partial snippets, then demo fallback."""
        if max_jobs <= 0:
            return []

        self._blocked_domains = {}
        self._fetch_stats = Counter()
        candidates = []
        candidates.extend(self.search_linkedin_via_dork(keywords, location))
        candidates.extend(self.search_jobstreet_via_dork(keywords, location))
        candidates.extend(self.search_indeed_via_dork(keywords, location))
        candidates.extend(self.search_glassdoor_via_dork(keywords, location))

        unique_candidates = list({job["url"]: job for job in candidates if job.get("url")}.values())
        verified_jobs = []
        partial_jobs = []
        for candidate in unique_candidates:
            enriched = self._enrich_job(candidate)
            if not enriched:
                continue
            if enriched.get("data_quality") == "verified_job_page":
                verified_jobs.append(enriched)
                self._fetch_stats["verified"] += 1
            elif enriched.get("data_quality") == "search_snippet_partial":
                partial_jobs.append(enriched)
                self._fetch_stats["partial"] += 1
            if len(verified_jobs) >= max_jobs:
                break

        remaining = max_jobs - min(len(verified_jobs), max_jobs)
        final_jobs = verified_jobs[:max_jobs] + partial_jobs[:remaining]
        synthetic_count = 0
        if not final_jobs and INCLUDE_SYNTHETIC_JOBS:
            final_jobs = self.generate_synthetic_jobs(keywords, location)[:max_jobs]
            synthetic_count = len(final_jobs)

        self._fetch_stats["synthetic"] = synthetic_count
        logger.info(
            "Job acquisition summary: "
            f"verified={self._fetch_stats['verified']}, "
            f"partial={self._fetch_stats['partial']}, "
            f"stale={self._fetch_stats['stale']}, "
            f"blocked={self._fetch_stats['blocked']}, "
            f"failed={self._fetch_stats['failed']}, "
            f"synthetic={self._fetch_stats['synthetic']}"
        )
        return final_jobs
