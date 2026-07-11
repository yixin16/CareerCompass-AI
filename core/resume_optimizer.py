"""
Resume Version Optimizer
A/B experimentation framework for tracking and comparing resume versions.
Stores version history in a local JSON file and computes score deltas.
"""

import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.logger import logger
from config import RESUME_VERSIONS_FILE, MAX_RESUME_VERSIONS


class ResumeVersionOptimizer:
    """
    Tracks multiple resume versions, scores them against job matches,
    and provides A/B comparison analytics.
    """

    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = Path(storage_path) if storage_path else RESUME_VERSIONS_FILE
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._versions = None  # Lazy-loaded cache

    # ─── Version Management ───────────────────────────────────

    def create_version(
        self,
        profile: Dict,
        label: str,
        resume_text: str = "",
    ) -> Dict:
        """
        Create a new resume version entry from a profile.

        Args:
            profile: The full resume profile dict from resume_analyzer
            label: Human-readable label (e.g. "Original Resume", "Tailored v2")
            resume_text: Raw resume text for hashing

        Returns:
            The new version dict.
        """
        timestamp = datetime.now()
        version_id = f"v{len(self.get_version_history()) + 1}_{timestamp.strftime('%Y%m%d_%H%M%S')}"

        # Extract skill summary
        skills_by_cat = profile.get("skills_by_category", {})
        all_skills = []
        for cat_skills in skills_by_cat.values():
            if isinstance(cat_skills, list):
                for s in cat_skills:
                    if isinstance(s, dict):
                        all_skills.append(s.get("skill", str(s)))
                    else:
                        all_skills.append(str(s))

        # Content hash for dedup detection
        content_hash = hashlib.md5(resume_text.encode()).hexdigest()[:12] if resume_text else ""

        version = {
            "version_id": version_id,
            "label": label,
            "timestamp": timestamp.isoformat(),
            "skill_count": profile.get("total_skills", len(all_skills)),
            "career_level": profile.get("career_level", "Unknown"),
            "experience_years": profile.get("experience", {}).get("total_years", 0) if isinstance(profile.get("experience"), dict) else 0,
            "top_skills": all_skills[:10],
            "profile_hash": content_hash,
            "scores": {
                "avg_match": 0.0,
                "max_match": 0.0,
                "excellent_count": 0,
                "strong_count": 0,
                "good_count": 0,
                "total_jobs": 0,
            },
        }

        # Save to history
        versions = self.get_version_history()
        versions.append(version)
        self._save_versions(versions)

        logger.info(f"📝 Resume version created: {version_id} ({label})")
        return version

    def score_version(
        self,
        version_id: str,
        matches: List[Dict],
    ) -> Dict:
        """
        Score a resume version against job match results.

        Args:
            version_id: The version to update
            matches: List of match result dicts from job_matcher

        Returns:
            Updated version dict with scores populated.
        """
        versions = self.get_version_history()

        for version in versions:
            if version["version_id"] == version_id:
                if not matches:
                    break

                scores_list = [m.get("overall_score", 0) for m in matches]

                version["scores"] = {
                    "avg_match": round(sum(scores_list) / len(scores_list), 4),
                    "max_match": round(max(scores_list), 4),
                    "excellent_count": sum(1 for s in scores_list if s >= 0.85),
                    "strong_count": sum(1 for s in scores_list if 0.70 <= s < 0.85),
                    "good_count": sum(1 for s in scores_list if 0.55 <= s < 0.70),
                    "total_jobs": len(matches),
                }

                self._save_versions(versions)
                logger.info(f"📊 Version {version_id} scored: avg={version['scores']['avg_match']:.1%}")
                return version

        logger.warning(f"Version {version_id} not found.")
        return {}

    def compare_versions(
        self,
        version_a_id: str,
        version_b_id: str,
    ) -> Dict:
        """
        Compare two resume versions and compute deltas.

        Returns:
            {
                "version_a": {...}, "version_b": {...},
                "deltas": {
                    "avg_match": +0.158, "skill_count": +4,
                    "excellent_count": +3, ...
                },
                "winner": "version_b",
                "improvement_pct": 25.4
            }
        """
        versions = {v["version_id"]: v for v in self.get_version_history()}

        a = versions.get(version_a_id)
        b = versions.get(version_b_id)

        if not a or not b:
            return {"error": "One or both versions not found."}

        a_scores = a.get("scores", {})
        b_scores = b.get("scores", {})

        deltas = {
            "avg_match": round(b_scores.get("avg_match", 0) - a_scores.get("avg_match", 0), 4),
            "max_match": round(b_scores.get("max_match", 0) - a_scores.get("max_match", 0), 4),
            "excellent_count": b_scores.get("excellent_count", 0) - a_scores.get("excellent_count", 0),
            "strong_count": b_scores.get("strong_count", 0) - a_scores.get("strong_count", 0),
            "skill_count": b.get("skill_count", 0) - a.get("skill_count", 0),
        }

        # Determine winner
        a_avg = a_scores.get("avg_match", 0)
        b_avg = b_scores.get("avg_match", 0)

        if b_avg > a_avg:
            winner = version_b_id
        elif a_avg > b_avg:
            winner = version_a_id
        else:
            winner = "tie"

        improvement_pct = 0.0
        if a_avg > 0:
            improvement_pct = round(((b_avg - a_avg) / a_avg) * 100, 1)

        return {
            "version_a": a,
            "version_b": b,
            "deltas": deltas,
            "winner": winner,
            "improvement_pct": improvement_pct,
        }

    def get_version_history(self) -> List[Dict]:
        """Load all versions from JSON store."""
        if self._versions is not None:
            return self._versions

        if not self.storage_path.exists():
            self._versions = []
            return self._versions

        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                self._versions = json.load(f)
        except (json.JSONDecodeError, IOError):
            self._versions = []

        return self._versions

    def get_best_version(self) -> Optional[Dict]:
        """Return the version with the highest avg_match score."""
        versions = self.get_version_history()
        if not versions:
            return None

        scored = [v for v in versions if v.get("scores", {}).get("total_jobs", 0) > 0]
        if not scored:
            return None

        return max(scored, key=lambda v: v["scores"]["avg_match"])

    def get_score_trend(self) -> List[Dict]:
        """
        Return a list of {label, timestamp, avg_match} for trend plotting.
        """
        versions = self.get_version_history()
        trend = []
        for v in versions:
            if v.get("scores", {}).get("total_jobs", 0) > 0:
                trend.append({
                    "label": v["label"],
                    "version_id": v["version_id"],
                    "timestamp": v["timestamp"],
                    "avg_match": v["scores"]["avg_match"],
                    "skill_count": v.get("skill_count", 0),
                })
        return trend

    def delete_version(self, version_id: str) -> bool:
        """Delete a version by ID."""
        versions = self.get_version_history()
        original_len = len(versions)
        versions = [v for v in versions if v["version_id"] != version_id]

        if len(versions) < original_len:
            self._save_versions(versions)
            return True
        return False

    # ─── Private Helpers ──────────────────────────────────────

    def _save_versions(self, versions: List[Dict]):
        """Persist versions to JSON file."""
        # Enforce max versions
        if len(versions) > MAX_RESUME_VERSIONS:
            versions = versions[-MAX_RESUME_VERSIONS:]

        self._versions = versions

        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(versions, f, indent=2, default=str)
