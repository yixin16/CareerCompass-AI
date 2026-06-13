"""
Shared analysis pipeline for CLI and Streamlit entrypoints.

The pipeline keeps orchestration in one place while allowing UI layers to
provide their own progress callback and rendering.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional

from core.resume_parser import ResumeParser
from core.resume_analyzer import UltraIntelligentResumeAnalyzer
from core.job_scraper import MultiSourceJobScraper
from core.job_matcher import IntelligentJobMatcher
from core.gap_analyzer import SkillGapAnalyzer
from core.learning_roadmap import LearningRoadmapGenerator
from core.market_intelligence import MarketIntelligenceEngine
from core.skill_graph import SkillDependencyResolver
from core.resume_optimizer import ResumeVersionOptimizer
from utils.visualizer import ReportVisualizer
from config import OUTPUT_DIR


ProgressCallback = Optional[Callable[[str], None]]


class CareerAnalysisPipeline:
    """Runs the resume -> jobs -> matches -> gaps -> roadmap workflow."""

    def __init__(self, output_dir: Path = OUTPUT_DIR):
        self.output_dir = Path(output_dir)

    def run_resume_market_analysis(
        self,
        resume_path: Path,
        keywords: List[str],
        location: str,
        max_jobs: int = 10,
        api_key: Optional[str] = None,
        progress: ProgressCallback = None,
    ) -> Dict:
        def emit(message: str):
            if progress:
                progress(message)

        emit("📄 Reading file and parsing text...")
        resume_text = ResumeParser.extract_text(Path(resume_path))

        emit("🧠 AI analyzing skills & experience...")
        analyzer = UltraIntelligentResumeAnalyzer()
        profile = analyzer.analyze_resume(resume_text)

        emit("📝 Saving resume version...")
        version_optimizer = ResumeVersionOptimizer()
        current_version = version_optimizer.create_version(
            profile,
            label="Uploaded Resume",
            resume_text=resume_text,
        )

        emit("🌍 Scouring the web for live jobs...")
        scraper = MultiSourceJobScraper()
        jobs = scraper.search_all_sources(keywords, location, max_jobs=max_jobs)

        matches = []
        gaps = {}
        roadmap = {}
        market_snapshot = {}
        market_history = []
        dependency_chain = {}

        if jobs:
            emit("🤝 Calculating match scores...")
            matcher = IntelligentJobMatcher()
            matches = [
                matcher.match_with_intelligent_insights(profile, job)
                for job in jobs
            ]
            matches.sort(key=lambda x: x.get("overall_score", 0), reverse=True)

            version_optimizer.score_version(current_version["version_id"], matches)

            emit("🎓 Identifying skill gaps & building roadmap...")
            gap_analyzer = SkillGapAnalyzer()
            gaps = gap_analyzer.analyze_gaps(profile, matches)
            skills_to_learn = (
                gaps.get("critical_gaps", [])[:5]
                + gaps.get("medium_priority_gaps", [])[:3]
            )

            roadmap_gen = LearningRoadmapGenerator(api_key=api_key)
            roadmap = roadmap_gen.create_personalized_roadmap(
                missing_skills=skills_to_learn,
                resume_profile=profile,
            )

            emit("📈 Computing market intelligence...")
            market_engine = MarketIntelligenceEngine()
            market_snapshot = market_engine.generate_market_snapshot(jobs, keywords, location)
            market_history = market_engine.load_historical_snapshots(keywords, location)

            emit("🗺️ Building skill dependency graph...")
            known_skills = self._flatten_profile_skills(profile)
            gap_severity_map = {
                g.get("skill", ""): g.get("severity_score", 0)
                for g in gaps.get("detailed_analysis", [])
                if isinstance(g, dict)
            }
            dependency_chain = SkillDependencyResolver().build_dependency_chain(
                missing_skills=skills_to_learn,
                known_skills=known_skills,
                gap_severity=gap_severity_map,
            )

            emit("📊 Generating charts...")
            self.output_dir.mkdir(exist_ok=True)
            visualizer = ReportVisualizer(self.output_dir)
            skills_by_category = profile.get("skills_by_category", {})
            if skills_by_category:
                visualizer.generate_skill_radar(skills_by_category)
            visualizer.generate_market_wordcloud(jobs)

        return {
            "resume_text": resume_text,
            "profile": profile,
            "current_version": current_version,
            "jobs": jobs,
            "matches": matches,
            "gaps": gaps,
            "roadmap": roadmap,
            "market_snapshot": market_snapshot,
            "market_history": market_history,
            "dependency_chain": dependency_chain,
        }

    @staticmethod
    def _flatten_profile_skills(profile: Dict) -> List[str]:
        known_skills = []
        for category_skills in profile.get("skills_by_category", {}).values():
            if not isinstance(category_skills, list):
                continue
            for skill in category_skills:
                if isinstance(skill, dict):
                    known_skills.append(skill.get("skill", ""))
                else:
                    known_skills.append(str(skill))
        return [skill for skill in known_skills if skill]
