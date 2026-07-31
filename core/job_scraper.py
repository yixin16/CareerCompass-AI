"""Job discovery with verified page extraction and explicit data provenance."""

import json
import random
import re
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional
from urllib.parse import unquote, urljoin, urlparse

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
    UNKNOWN_COMPANY_VALUES = {
        "", "unknown", "unknown company", "n/a", "na", "none",
        "not available", "not disclosed", "employer not disclosed",
        "we", "we are", "our client", "the company", "confidential company",
    }
    COMPANY_SOURCE_CONFIDENCE = {
        "schema_org": 1.0,
        "job_board_listing": 0.98,
        "page_visible_metadata": 0.94,
        "search_result_title": 0.84,
        "search_snippet": 0.68,
        "url_slug": 0.56,
        "legacy_candidate": 0.50,
        "not_disclosed": 0.0,
        "synthetic": 0.0,
    }

    def __init__(self, session: Optional[requests.Session] = None):
        self.session = session or requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-MY,en;q=0.9",
        })
        self._blocked_domains = {}
        self._fetch_stats = Counter()

    @classmethod
    def _clean_company(cls, value: object) -> str:
        """Normalize a possible employer name without inventing missing identity."""
        text = re.sub(r"\s+", " ", str(value or "")).strip(" \t\r\n-|·,:;")
        text = re.sub(
            r"\s*(?:\||[-–—])\s*(?:LinkedIn|Indeed(?:\.com)?|Glassdoor|JobStreet).*$",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip(" -–—|·,:;")
        text = re.sub(r"^(?:at|by)\s+", "", text, flags=re.IGNORECASE).strip()
        if text.lower() in cls.UNKNOWN_COMPANY_VALUES:
            return ""
        if len(text) < 2 or len(text) > 100:
            return ""
        lowered = text.lower()
        generic_markers = (
            "jobs in ", "job vacancies", "job search", "career opportunities",
            "apply now", "view job", "sign in",
        )
        if any(marker in lowered for marker in generic_markers):
            return ""
        if re.search(r"\b(?:jobs?|vacancies|employment|salaries)\b", lowered):
            return ""
        location_only = {
            "malaysia", "kuala lumpur", "selangor", "penang", "johor",
            "johor bahru", "putrajaya", "remote", "hybrid", "on-site", "onsite",
            "petaling jaya", "cyberjaya", "shah alam", "subang jaya",
            "george town", "bayan lepas", "singapore",
        }
        location_without_country = re.sub(
            r",?\s+(?:malaysia|singapore)$", "", lowered
        ).strip()
        if lowered in location_only or location_without_country in location_only:
            return ""
        return text

    @classmethod
    def _has_company(cls, value: object) -> bool:
        return bool(cls._clean_company(value))

    @classmethod
    def _apply_company_identity(
        cls,
        candidate: Dict,
        company: object = "",
        source: Optional[str] = None,
        confidence: Optional[float] = None,
    ) -> Dict:
        """Keep the strongest available employer identity and expose its provenance."""
        enriched = dict(candidate)
        current_company = cls._clean_company(enriched.get("company"))
        current_source = str(enriched.get("company_source") or "")
        current_confidence = float(
            enriched.get(
                "company_confidence",
                cls.COMPANY_SOURCE_CONFIDENCE.get(
                    current_source,
                    cls.COMPANY_SOURCE_CONFIDENCE["legacy_candidate"] if current_company else 0.0,
                ),
            )
            or 0.0
        )

        proposed_company = cls._clean_company(company)
        proposed_source = source or ("legacy_candidate" if proposed_company else "not_disclosed")
        proposed_confidence = float(
            cls.COMPANY_SOURCE_CONFIDENCE.get(proposed_source, 0.0)
            if confidence is None else confidence
        )
        if proposed_company and (not current_company or proposed_confidence > current_confidence):
            current_company = proposed_company
            current_source = proposed_source
            current_confidence = proposed_confidence
        elif current_company and not current_source:
            current_source = "legacy_candidate"
            current_confidence = max(
                current_confidence, cls.COMPANY_SOURCE_CONFIDENCE["legacy_candidate"]
            )

        if not current_company:
            current_company = "Employer not disclosed"
            current_source = "not_disclosed"
            current_confidence = 0.0

        enriched.update({
            "company": current_company,
            "company_source": current_source,
            "company_confidence": round(min(max(current_confidence, 0.0), 1.0), 2),
            "company_inferred": current_source in {
                "search_result_title", "search_snippet", "url_slug", "legacy_candidate",
            },
        })
        return enriched

    @classmethod
    def _identity_from_search_result(
        cls,
        raw_title: str,
        snippet: str,
        url: str,
        source_name: str,
        fallback_title: str,
    ) -> Dict:
        """Recover role and employer from common search-title, snippet, and URL patterns."""
        raw_title = re.sub(r"\s+", " ", raw_title or "").strip()
        core_title = re.sub(
            r"\s*(?:\||[-–—])\s*(?:LinkedIn|Indeed(?:\.com)?|Glassdoor|JobStreet).*$",
            "",
            raw_title,
            flags=re.IGNORECASE,
        ).strip()
        role = core_title or fallback_title
        company = ""
        company_source = "not_disclosed"

        hiring_match = re.match(
            r"^(?P<company>.+?)\s+hiring\s+(?P<role>.+?)(?:\s+in\s+[^|]+)?$",
            core_title,
            flags=re.IGNORECASE,
        )
        at_match = re.match(
            r"^(?P<role>.+?)\s+at\s+(?P<company>.+?)$",
            core_title,
            flags=re.IGNORECASE,
        )
        if hiring_match:
            company = cls._clean_company(hiring_match.group("company"))
            role = hiring_match.group("role").strip(" -–—|·")
        elif at_match:
            company = cls._clean_company(at_match.group("company"))
            role = at_match.group("role").strip(" -–—|·")
        else:
            pipe_parts = [part.strip() for part in core_title.split("|") if part.strip()]
            if len(pipe_parts) >= 2:
                possible_company = cls._clean_company(pipe_parts[1])
                if possible_company:
                    role = pipe_parts[0]
                    company = possible_company
            title_parts = [
                part.strip() for part in re.split(r"\s+[-–—]\s+", core_title) if part.strip()
            ]
            if not company and len(title_parts) >= 2:
                role = title_parts[0]
                possible_company = cls._clean_company(title_parts[1])
                if possible_company:
                    company = possible_company

        if company:
            company_source = "search_result_title"

        if not company:
            snippet_text = re.sub(r"\s+", " ", snippet or "").strip()
            snippet_patterns = (
                r"^(?P<company>[A-Z][A-Za-z0-9&.'()\- ]{1,80}?)\s+(?:is\s+)?(?:hiring|seeking|recruiting)\b",
                r"\bJoin\s+(?P<company>[A-Z][A-Za-z0-9&.'()\- ]{1,80}?)\s+as\b",
            )
            for pattern in snippet_patterns:
                match = re.search(pattern, snippet_text)
                if match:
                    company = cls._clean_company(match.group("company"))
                    if company:
                        company_source = "search_snippet"
                        break

        if not company and "linkedin" in source_name.lower():
            slug = unquote(urlparse(url).path.rstrip("/").split("/")[-1])
            slug = re.sub(r"-\d+$", "", slug)
            if "-at-" in slug:
                role_slug, company_slug = slug.rsplit("-at-", 1)
                company = cls._clean_company(company_slug.replace("-", " ").title())
                if company:
                    company_source = "url_slug"
                    if not role or role.lower() in {"unknown job", fallback_title.lower()}:
                        role = role_slug.replace("-", " ").title()

        role = re.sub(r"\s+", " ", role or fallback_title).strip(" -–—|·")
        if not role or role.lower() in {"my.jobstreet.com", "jobstreet", "unknown job"}:
            role = fallback_title
        return {
            "title": role,
            "company": company,
            "company_source": company_source,
            "company_confidence": cls.COMPANY_SOURCE_CONFIDENCE[company_source],
            "search_result_title": raw_title,
        }

    @classmethod
    def _merge_candidates(cls, existing: Dict, incoming: Dict) -> Dict:
        """Merge duplicate discoveries without allowing poorer metadata to win."""
        merged = dict(existing)
        existing_title = str(merged.get("title") or "").strip()
        incoming_title = str(incoming.get("title") or "").strip()
        if (
            incoming_title
            and incoming_title.lower() not in {"unknown job", "jobstreet", "my.jobstreet.com"}
            and (not existing_title or existing_title.lower() in {"unknown job", "jobstreet", "my.jobstreet.com"})
        ):
            merged["title"] = incoming_title

        for field in ("search_snippet", "description"):
            if len(str(incoming.get(field) or "")) > len(str(merged.get(field) or "")):
                merged[field] = incoming.get(field)
        for field in ("location", "posted_date", "search_result_title"):
            current = str(merged.get(field) or "").strip()
            proposed = str(incoming.get(field) or "").strip()
            if proposed and current.lower() in {"", "unknown", "n/a"}:
                merged[field] = proposed

        incoming_company = cls._clean_company(incoming.get("company"))
        merged = cls._apply_company_identity(
            merged,
            incoming_company,
            str(incoming.get("company_source") or "legacy_candidate"),
            float(incoming.get("company_confidence") or 0.0),
        )
        return merged

    @classmethod
    def _deduplicate_candidates(cls, candidates: Iterable[Dict]) -> List[Dict]:
        merged_by_url = {}
        order = []
        for candidate in candidates:
            url = str(candidate.get("url") or "").split("?", 1)[0]
            if not url:
                continue
            normalized = {**candidate, "url": url}
            if url not in merged_by_url:
                merged_by_url[url] = cls._apply_company_identity(normalized)
                order.append(url)
            else:
                merged_by_url[url] = cls._merge_candidates(merged_by_url[url], normalized)
        return [merged_by_url[url] for url in order]

    def _dork_search(
        self,
        site_domain: str,
        source_name: str,
        keywords: List[str],
        location: str,
        announce: bool = True,
    ) -> List[Dict]:
        """Discover candidate job URLs. Snippets are never treated as descriptions."""
        if not DDG_AVAILABLE:
            logger.warning("DuckDuckGo library missing. Please run: pip install ddgs")
            return []

        if announce:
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
                    raw_title = result.get("title", "Unknown Job")
                    identity = self._identity_from_search_result(
                        raw_title,
                        result.get("body", ""),
                        link,
                        source_name,
                        keyword,
                    )
                    candidate = {
                        "title": identity["title"],
                        "company": identity["company"],
                        "company_source": identity["company_source"],
                        "company_confidence": identity["company_confidence"],
                        "search_result_title": identity["search_result_title"],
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
                    }
                    candidates.append(self._apply_company_identity(candidate))
                time.sleep(random.uniform(0.25, 0.75))
            except Exception as exc:
                logger.warning(f"  {source_name} discovery failed for '{keyword}': {exc}")

        if announce:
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

    @classmethod
    def _company_name(cls, posting: Dict) -> str:
        organization = posting.get("hiringOrganization", {})
        if isinstance(organization, dict):
            return cls._clean_company(organization.get("name"))
        return cls._clean_company(organization)

    @classmethod
    def _enrich_from_page_metadata(cls, candidate: Dict, soup: BeautifulSoup) -> Dict:
        """Use explicit visible company elements or page-title metadata for partial records."""
        enriched = dict(candidate)
        company_selectors = (
            '[data-automation="jobCompany"]',
            '[data-testid="inlineHeader-companyName"]',
            '.topcard__org-name-link',
            '.topcard__flavor',
        )
        for selector in company_selectors:
            element = soup.select_one(selector)
            company = cls._clean_company(element.get_text(" ", strip=True) if element else "")
            if company:
                return cls._apply_company_identity(
                    enriched, company, "page_visible_metadata"
                )

        page_titles = []
        for attrs in (
            {"property": "og:title"},
            {"name": "twitter:title"},
        ):
            element = soup.find("meta", attrs=attrs)
            if element and element.get("content"):
                page_titles.append(str(element.get("content")))
        if soup.title and soup.title.get_text(strip=True):
            page_titles.append(soup.title.get_text(" ", strip=True))

        for page_title in page_titles:
            identity = cls._identity_from_search_result(
                page_title,
                str(candidate.get("search_snippet") or ""),
                str(candidate.get("url") or ""),
                str(candidate.get("source") or ""),
                str(candidate.get("title") or "Job opening"),
            )
            if identity["title"] and str(enriched.get("title") or "").lower() in {
                "", "unknown job", "job opening",
            }:
                enriched["title"] = identity["title"]
            if identity["company"]:
                enriched = cls._apply_company_identity(
                    enriched,
                    identity["company"],
                    "page_visible_metadata",
                    cls.COMPANY_SOURCE_CONFIDENCE["page_visible_metadata"],
                )
                break
        return cls._apply_company_identity(enriched)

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
        candidate = self._enrich_from_page_metadata(candidate, soup)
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
        structured_candidate = dict(candidate)
        structured_candidate.update({
            "title": title,
            "location": location,
            "posted_date": posted_date,
        })
        if company:
            structured_candidate = self._apply_company_identity(
                structured_candidate, company, "schema_org"
            )
        if len(description) < self.MIN_DESCRIPTION_CHARS or any(marker in lowered for marker in blocked_markers):
            return self._make_partial(structured_candidate, "incomplete_job_page")

        enriched = self._apply_company_identity(
            structured_candidate,
            company,
            "schema_org" if company else None,
        )
        enriched.update({
            "title": title,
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

        partial = self._apply_company_identity(candidate)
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

    @staticmethod
    def _jobstreet_slug(value: str) -> str:
        """Convert a search term to JobStreet's readable URL slug format."""
        return re.sub(r'-+', '-', re.sub(r'[^a-z0-9]+', '-', value.lower())).strip('-')

    def _parse_jobstreet_listing_page(
        self,
        html: str,
        page_url: str,
        fallback_location: str,
    ) -> List[Dict]:
        """Extract individual JobStreet job cards from a public search-results page."""
        soup = BeautifulSoup(html, "lxml")
        candidates = []
        seen_urls = set()
        title_links = soup.select(
            'a[data-automation="jobTitle"], a[href*="/job/"]'
        )
        for link in title_links:
            href = (link.get("href") or "").strip()
            absolute_url = urljoin(page_url, href)
            if not re.search(r'my\.jobstreet\.com/job/\d+', absolute_url, re.IGNORECASE):
                continue
            clean_url = absolute_url.split("?", 1)[0]
            if clean_url in seen_urls:
                continue

            card = link.find_parent("article")
            if card is None:
                card = link.find_parent(attrs={"data-automation": re.compile(r"job", re.I)})
            if card is None:
                card = link.parent

            def card_text(selector: str) -> str:
                element = card.select_one(selector) if card else None
                return element.get_text(" ", strip=True) if element else ""

            title = (
                link.get_text(" ", strip=True)
                or str(link.get("aria-label") or "").strip()
                or str(link.get("title") or "").strip()
            )
            # Cards can contain an image link before the actual title link.
            # Wait for the readable anchor so URL de-duplication does not keep
            # an "Unknown Job" record and discard the useful title later.
            if not title:
                continue
            company = card_text('[data-automation="jobCompany"]')
            location = card_text('[data-automation="jobLocation"]') or fallback_location
            snippet = card_text('[data-automation="jobShortDescription"]')
            if not snippet and card:
                snippet = card.get_text(" ", strip=True)
            snippet = re.sub(r'\s+', ' ', snippet).strip()

            candidate = {
                "title": title,
                "company": company,
                "company_source": "job_board_listing" if company else "not_disclosed",
                "company_confidence": (
                    self.COMPANY_SOURCE_CONFIDENCE["job_board_listing"] if company else 0.0
                ),
                "location": location,
                "search_snippet": snippet,
                "description": "",
                "url": clean_url,
                "source": "JobStreet",
                "posted_date": "Unknown",
                "description_source": "search_snippet_only",
                "data_quality": "unverified",
                "partial_reason": None,
                "score_confidence": 0.0,
                "score_capped": False,
                "is_synthetic": False,
            }
            candidates.append(self._apply_company_identity(candidate))
            seen_urls.add(clean_url)
        return candidates

    def _search_jobstreet_listing_pages(
        self,
        keywords: List[str],
        location: str,
    ) -> List[Dict]:
        """Discover current Malaysian JobStreet cards from its public listing pages."""
        candidates = []
        location_slug = self._jobstreet_slug(location) or "malaysia"
        for keyword in keywords:
            keyword_slug = self._jobstreet_slug(keyword)
            if not keyword_slug:
                continue
            page_url = f"https://my.jobstreet.com/{keyword_slug}-jobs/in-{location_slug}"
            try:
                response = self.session.get(
                    page_url,
                    timeout=self.REQUEST_TIMEOUT_SECONDS,
                    allow_redirects=True,
                )
                if response.status_code >= 400:
                    logger.debug(
                        f"JobStreet listing discovery returned HTTP {response.status_code}: {page_url}"
                    )
                    continue
                candidates.extend(
                    self._parse_jobstreet_listing_page(response.text, response.url, location)
                )
            except requests.RequestException as exc:
                logger.debug(f"JobStreet listing discovery failed for '{keyword}': {exc}")
        return candidates

    def search_jobstreet_via_dork(self, keywords: List[str], location: str) -> List[Dict]:
        logger.info("  Searching JobStreet via current listing pages and DuckDuckGo...")
        candidates = self._search_jobstreet_listing_pages(keywords, location)
        for search_scope in ("my.jobstreet.com/job/", "my.jobstreet.com"):
            candidates.extend(
                self._dork_search(
                    search_scope, "JobStreet", keywords, location, announce=False
                )
            )
        # Reject legacy/aggregate links and keep only individual vacancy URLs.
        individual_jobs = self._deduplicate_candidates(
            job for job in candidates
            if re.search(r'my\.jobstreet\.com/job/\d+', job.get("url", ""), re.IGNORECASE)
        )
        logger.info(f"    -> Discovered {len(individual_jobs)} candidate URLs on JobStreet")
        return individual_jobs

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
                "company_source": "synthetic",
                "company_confidence": 0.0,
                "company_inferred": False,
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

        unique_candidates = self._deduplicate_candidates(candidates)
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
        identified_companies = sum(
            self._has_company(job.get("company")) for job in final_jobs
        )
        undisclosed_companies = len(final_jobs) - identified_companies
        logger.info(
            "Job acquisition summary: "
            f"verified={self._fetch_stats['verified']}, "
            f"partial={self._fetch_stats['partial']}, "
            f"stale={self._fetch_stats['stale']}, "
            f"blocked={self._fetch_stats['blocked']}, "
            f"failed={self._fetch_stats['failed']}, "
            f"synthetic={self._fetch_stats['synthetic']}, "
            f"company_identified={identified_companies}, "
            f"company_undisclosed={undisclosed_companies}"
        )
        return final_jobs
