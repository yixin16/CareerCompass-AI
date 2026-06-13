"""
Market Intelligence Engine
Transforms static job scraping into temporal analytics:
- Skill frequency analysis across all scraped jobs
- Demand ranking with domain-weighted scoring
- Technology trend detection (rising/declining/stable)
- Salary signal extraction from job descriptions
- Snapshot persistence for time-series analysis
"""

import re
import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

import numpy as np
import pandas as pd

from utils.logger import logger

try:
    from core.semantic_matcher import SemanticMatcher
except ImportError:
    SemanticMatcher = None


class MarketIntelligenceEngine:
    """
    Computes market analytics from scraped job data and maintains
    historical snapshots for trend detection.
    """

    # Domain weights for demand scoring (higher = more impactful gap)
    DOMAIN_WEIGHTS = {
        "Programming": 1.5,
        "Data & AI": 1.4,
        "Cloud & DevOps": 1.3,
        "Web & UI": 1.2,
        "Soft Skills": 0.8,
        "Other": 1.0,
    }

    # Trend classification thresholds (percentage point change)
    TREND_THRESHOLDS = {
        "rising": 5.0,       # +5pp → rising
        "declining": -5.0,   # -5pp → declining
    }

    # Salary regex patterns (supports USD, MYR, SGD, EUR, GBP ranges)
    SALARY_PATTERNS = [
        # "$80,000 - $120,000" or "$80K-$120K"
        r'\$\s?([\d,]+)\s*[kK]?\s*[-–to]+\s*\$?\s*([\d,]+)\s*[kK]?',
        # "RM 5,000 - RM 10,000" or "RM5000-RM10000"
        r'RM\s?([\d,]+)\s*[-–to]+\s*RM?\s*([\d,]+)',
        # "SGD 6000 - 12000"
        r'SGD\s?([\d,]+)\s*[-–to]+\s*SGD?\s*([\d,]+)',
        # "$120K", "$80,000" (single value)
        r'\$\s?([\d,]+)\s*[kK]',
        r'\$\s?([\d,]+)',
        # "RM 8000" (single value)
        r'RM\s?([\d,]+)',
    ]

    def __init__(self, snapshots_dir: Optional[Path] = None):
        self.snapshots_dir = snapshots_dir or Path("data/market_snapshots")
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._matcher = None

    @property
    def matcher(self):
        """Lazy-load SemanticMatcher singleton."""
        if self._matcher is None and SemanticMatcher is not None:
            self._matcher = SemanticMatcher()
        return self._matcher

    # ─── Core Analytics ────────────────────────────────────────

    def compute_skill_frequency(self, jobs: List[Dict]) -> Dict[str, float]:
        """
        Count each skill's appearance frequency across all jobs as a percentage.

        Returns:
            {"Python": 85.2, "Docker": 63.1, ...} (sorted descending)
        """
        if not jobs:
            return {}

        total_jobs = len(jobs)
        skill_counter = Counter()

        for job in jobs:
            desc = job.get("description", "") + " " + job.get("title", "")
            desc_lower = desc.lower()

            known_skills = []
            if self.matcher:
                known_skills = self.matcher.extract_known_skills(desc)
                for skill in known_skills:
                    skill_counter[skill] += 1

            # Extract candidate skill tokens
            tokens = set(re.findall(r'\b[A-Z][a-zA-Z+#.]+(?:\s[A-Z][a-zA-Z]+)?\b', desc))
            tokens.update(re.findall(r'\b[a-z]+(?:[._-][a-z]+)+\b', desc_lower))  # e.g. scikit-learn
            known_keys = {skill.lower() for skill in known_skills}
            tokens = {token for token in tokens if token.lower() not in known_keys}

            # Validate via semantic matcher if available
            if self.matcher:
                validated = self.matcher.batch_filter_skills(list(tokens), threshold=0.35)
                for skill in validated:
                    skill_counter[skill] += 1
            else:
                for token in tokens:
                    if len(token) >= 2:
                        skill_counter[token] += 1

        # Convert to percentage
        frequency = {
            skill: round((count / total_jobs) * 100, 1)
            for skill, count in skill_counter.most_common()
        }
        return frequency

    def compute_skill_demand_ranking(self, jobs: List[Dict]) -> List[Dict]:
        """
        Rank skills by weighted demand score = frequency × domain_weight.

        Returns:
            [{"skill": "Python", "frequency_pct": 85.2, "domain": "Programming",
              "weight": 1.5, "demand_score": 127.8, "rank": 1}, ...]
        """
        frequency = self.compute_skill_frequency(jobs)
        if not frequency:
            return []

        ranking = []
        for skill, freq_pct in frequency.items():
            # Classify domain
            domain = "Other"
            if self.matcher:
                domain = self.matcher.classify_category(skill)

            weight = self.DOMAIN_WEIGHTS.get(domain, 1.0)
            demand_score = round(freq_pct * weight, 2)

            ranking.append({
                "skill": skill,
                "frequency_pct": freq_pct,
                "domain": domain,
                "weight": weight,
                "demand_score": demand_score,
            })

        # Sort by demand_score descending
        ranking.sort(key=lambda x: x["demand_score"], reverse=True)

        # Add rank
        for i, item in enumerate(ranking):
            item["rank"] = i + 1

        return ranking

    def detect_technology_trends(
        self,
        current_freq: Dict[str, float],
        historical_freq: Dict[str, float],
    ) -> List[Dict]:
        """
        Compare current vs. historical skill frequencies to detect trends.

        Returns:
            [{"skill": "Docker", "current": 72.5, "previous": 60.2,
              "delta": +12.3, "trend": "rising"}, ...]
        """
        if not current_freq or not historical_freq:
            return []

        all_skills = set(current_freq.keys()) | set(historical_freq.keys())
        trends = []

        for skill in all_skills:
            curr = current_freq.get(skill, 0.0)
            prev = historical_freq.get(skill, 0.0)
            delta = round(curr - prev, 1)

            if delta >= self.TREND_THRESHOLDS["rising"]:
                trend = "rising"
            elif delta <= self.TREND_THRESHOLDS["declining"]:
                trend = "declining"
            else:
                trend = "stable"

            trends.append({
                "skill": skill,
                "current": curr,
                "previous": prev,
                "delta": delta,
                "trend": trend,
            })

        # Sort: rising first, then by absolute delta
        trends.sort(key=lambda x: (-abs(x["delta"]), x["skill"]))
        return trends

    def estimate_salary_signals(self, jobs: List[Dict]) -> Dict:
        """
        Extract salary numbers from job descriptions using regex.

        Returns:
            {"min": 80000, "max": 150000, "median": 110000,
             "currency": "USD", "mentions": 12, "raw_values": [...]}
        """
        all_values = []
        currency_counts = Counter()

        for job in jobs:
            text = job.get("description", "") + " " + job.get("title", "")

            for pattern in self.SALARY_PATTERNS:
                matches = re.findall(pattern, text)
                for match in matches:
                    if isinstance(match, tuple):
                        for val_str in match:
                            val = self._parse_salary_value(val_str)
                            if val and 1000 <= val <= 1_000_000:
                                all_values.append(val)
                    else:
                        val = self._parse_salary_value(match)
                        if val and 1000 <= val <= 1_000_000:
                            all_values.append(val)

            # Detect currency
            if "RM" in text or "MYR" in text:
                currency_counts["MYR"] += 1
            elif "SGD" in text:
                currency_counts["SGD"] += 1
            elif "$" in text or "USD" in text:
                currency_counts["USD"] += 1

        if not all_values:
            return {
                "min": 0, "max": 0, "median": 0,
                "currency": "Unknown", "mentions": 0, "raw_values": [],
            }

        currency = currency_counts.most_common(1)[0][0] if currency_counts else "Unknown"

        return {
            "min": int(min(all_values)),
            "max": int(max(all_values)),
            "median": int(np.median(all_values)),
            "currency": currency,
            "mentions": len(all_values),
            "raw_values": sorted(all_values),
        }

    # ─── Snapshot Management ───────────────────────────────────

    def generate_market_snapshot(
        self,
        jobs: List[Dict],
        keywords: List[str],
        location: str,
    ) -> Dict:
        """
        Bundle all analytics + metadata into a timestamped snapshot.
        """
        logger.info("📸 Generating market intelligence snapshot...")

        skill_freq = self.compute_skill_frequency(jobs)
        demand_ranking = self.compute_skill_demand_ranking(jobs)
        salary_signals = self.estimate_salary_signals(jobs)

        snapshot = {
            "timestamp": datetime.now().isoformat(),
            "keywords": keywords,
            "location": location,
            "total_jobs": len(jobs),
            "skill_frequency": skill_freq,
            "demand_ranking": demand_ranking[:30],  # Top 30 for storage
            "salary_signals": salary_signals,
            "top_requirements": [r["skill"] for r in demand_ranking[:15]],
        }

        # Save to disk
        self._save_snapshot(snapshot, keywords, location)
        return snapshot

    def _save_snapshot(self, snapshot: Dict, keywords: List[str], location: str):
        """Persist snapshot as timestamped JSON."""
        date_str = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        kw_slug = "_".join(k.replace(" ", "-") for k in keywords[:2])
        filename = f"{date_str}_{kw_slug}_{location}.json"
        filepath = self.snapshots_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, default=str)

        logger.info(f"  💾 Snapshot saved: {filepath.name}")

        # Prune old snapshots (keep max 50)
        self._prune_old_snapshots(max_keep=50)

    def _prune_old_snapshots(self, max_keep: int = 50):
        """Remove oldest snapshots if exceeding max_keep."""
        files = sorted(self.snapshots_dir.glob("*.json"))
        if len(files) > max_keep:
            for old_file in files[: len(files) - max_keep]:
                old_file.unlink()

    def load_historical_snapshots(
        self,
        keywords: Optional[List[str]] = None,
        location: Optional[str] = None,
    ) -> List[Dict]:
        """
        Load historical snapshots, optionally filtered by keywords/location.
        """
        snapshots = []
        for filepath in sorted(self.snapshots_dir.glob("*.json")):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    snap = json.load(f)

                # Optional filtering
                if keywords:
                    snap_kw = set(k.lower() for k in snap.get("keywords", []))
                    query_kw = set(k.lower() for k in keywords)
                    if not snap_kw & query_kw:
                        continue

                if location and snap.get("location", "").lower() != location.lower():
                    continue

                snapshots.append(snap)
            except (json.JSONDecodeError, KeyError):
                continue

        return snapshots

    def analyze_time_series(self, snapshots: List[Dict]) -> Optional[pd.DataFrame]:
        """
        Build a time-series DataFrame from historical snapshots:
        rows = timestamps, columns = skills, values = frequency %

        Returns None if fewer than 2 snapshots.
        """
        if len(snapshots) < 2:
            return None

        records = []
        for snap in snapshots:
            row = {"timestamp": snap["timestamp"]}
            row.update(snap.get("skill_frequency", {}))
            records.append(row)

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").set_index("timestamp")

        # Keep only skills that appear in at least 2 snapshots
        valid_cols = [c for c in df.columns if df[c].notna().sum() >= 2]
        df = df[valid_cols].fillna(0)

        return df

    # ─── Private Helpers ───────────────────────────────────────

    @staticmethod
    def _parse_salary_value(val_str: str) -> Optional[int]:
        """Parse a salary string like '80,000' or '80K' into an integer."""
        if not val_str:
            return None
        cleaned = val_str.replace(",", "").replace(" ", "").strip()
        try:
            value = float(cleaned)
            # Handle K notation
            if value < 1000:
                value *= 1000
            return int(value)
        except ValueError:
            return None
