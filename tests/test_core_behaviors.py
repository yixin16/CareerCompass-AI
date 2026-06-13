from core.resume_parser import ResumeParser


class DummySemanticMatcher:
    canonical = {
        "python": "Python",
        "sql": "SQL",
        "aws": "AWS",
        "amazon web services": "AWS",
        "docker": "Docker",
        "kubernetes": "Kubernetes",
        "pytorch": "PyTorch",
    }

    categories = {
        "Python": "Programming",
        "SQL": "Programming",
        "AWS": "Cloud & DevOps",
        "Docker": "Cloud & DevOps",
        "Kubernetes": "Cloud & DevOps",
        "PyTorch": "Data & AI",
    }

    def extract_known_skills(self, text):
        text_lower = text.lower()
        found = []
        for alias, canonical in self.canonical.items():
            if alias in text_lower and canonical not in found:
                found.append(canonical)
        return found

    def normalize_skill(self, skill):
        return self.canonical.get(str(skill).lower())

    def batch_filter_skills(self, candidates, threshold=0.35):
        found = []
        for candidate in candidates:
            canonical = self.normalize_skill(candidate) or candidate
            if canonical in self.categories and canonical not in found:
                found.append(canonical)
        return found

    def batch_classify_categories(self, skills):
        categorized = {
            "Programming": [],
            "Data & AI": [],
            "Web & UI": [],
            "Cloud & DevOps": [],
            "Soft Skills": [],
        }
        for skill in skills:
            categorized[self.categories.get(skill, "Programming")].append(skill)
        return categorized

    def find_best_match(self, query, options, threshold=0.65):
        query_norm = self.normalize_skill(query) or query
        for option in options:
            option_norm = self.normalize_skill(option) or option
            if query_norm.lower() == option_norm.lower():
                return option, 1.0
        return None, 0.0

    def get_similarity(self, text1, text2):
        return 0.5

    def classify_category(self, skill):
        canonical = self.normalize_skill(skill) or skill
        return self.categories.get(canonical, "Programming")


def test_resume_parser_clean_text_collapses_whitespace():
    raw = "Python\t\tDeveloper\n\n\nBuilt APIs\x00 with SQL"

    assert ResumeParser._clean_text(raw) == "Python Developer\n\nBuilt APIs with SQL"


def test_resume_analyzer_uses_full_year_ranges(monkeypatch):
    from core import resume_analyzer

    monkeypatch.setattr(resume_analyzer, "SemanticMatcher", DummySemanticMatcher)
    analyzer = resume_analyzer.UltraIntelligentResumeAnalyzer()

    result = analyzer._calculate_experience_robust(
        "Software Engineer\nJan 2020 - Dec 2022\nML Engineer\n2022 - Present"
    )

    assert result["total_years"] >= 6
    assert result["seniority_level"] in {"Mid-Senior", "Senior"}


def test_resume_analyzer_extracts_known_skills_before_semantic_guessing(monkeypatch):
    from core import resume_analyzer

    monkeypatch.setattr(resume_analyzer, "SemanticMatcher", DummySemanticMatcher)
    analyzer = resume_analyzer.UltraIntelligentResumeAnalyzer()

    skills = analyzer.extract_skills_dynamically("Built Python and SQL pipelines on Amazon Web Services.")
    flattened = [item["skill"] for group in skills.values() for item in group]

    assert "Python" in flattened
    assert "SQL" in flattened
    assert "AWS" in flattened


def test_job_matcher_uses_configured_score_breakdown(monkeypatch):
    from core import job_matcher

    monkeypatch.setattr(job_matcher, "SemanticMatcher", DummySemanticMatcher)
    matcher = job_matcher.IntelligentJobMatcher()

    result = matcher.match_with_intelligent_insights(
        resume_profile={
            "skills_by_category": {"Programming": [{"skill": "Python"}]},
            "experience": {"total_years": 3},
            "career_level": "Mid-Level",
        },
        job={
            "title": "Python Developer",
            "company": "ExampleCo",
            "description": "Requires Python, SQL, Docker, and 2 years experience.",
        },
    )

    assert result["skill_match"]["match_count"] == 1
    assert result["skill_match"]["total_reqs"] == 3
    assert set(result["score_breakdown"]) == {"skills", "title", "experience"}
    assert result["overall_score"] > 0


def test_gap_analyzer_clusters_aliases(monkeypatch):
    from core import gap_analyzer

    monkeypatch.setattr(gap_analyzer, "SemanticMatcher", DummySemanticMatcher)
    analyzer = gap_analyzer.SkillGapAnalyzer()

    result = analyzer.analyze_gaps(
        {},
        [
            {"skill_match": {"missing_required": ["AWS"]}},
            {"skill_match": {"missing_required": ["Amazon Web Services"]}},
        ],
    )

    aws_gap = next(item for item in result["detailed_analysis"] if item["skill"] == "AWS")
    assert aws_gap["frequency"] == 2
