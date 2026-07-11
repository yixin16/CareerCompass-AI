import io
import json
import gc
import logging
import sys
import tempfile
import types
import wave
from pathlib import Path

import pytest
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _wav_bytes(duration_seconds=2.0, sample_rate=8000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * int(duration_seconds * sample_rate))
    return buffer.getvalue()


def test_audio_is_read_once_without_consuming_stream_and_uses_wav_header():
    from utils.audio import read_audio_bytes, wav_duration_seconds

    stream = io.BytesIO(_wav_bytes(duration_seconds=2.5))
    stream.seek(7)
    data = read_audio_bytes(stream)

    assert stream.tell() == 7
    assert wav_duration_seconds(data) == pytest.approx(2.5, abs=0.001)
    assert wav_duration_seconds(b"not a wave file") == 0.0


def test_streamlit_source_never_prefills_or_globalizes_groq_credentials():
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")

    assert 'os.environ["GROQ_API_KEY"]' not in source
    assert "os.environ['GROQ_API_KEY']" not in source
    assert "value=server_groq_key" not in source
    assert 'value=""' in source


def test_streamlit_app_starts_with_server_key_hidden(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-only-not-a-real-key")
    streamlit_temp = PROJECT_ROOT / ".streamlit_testing"
    streamlit_temp.mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(streamlit_temp))

    class WorkspaceTemporaryDirectory:
        def __init__(self, *args, **kwargs):
            self.name = str(streamlit_temp)

        def cleanup(self):
            pass

    monkeypatch.setattr(tempfile, "TemporaryDirectory", WorkspaceTemporaryDirectory)
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90).run()

    assert not app.exception
    key_inputs = [widget for widget in app.text_input if widget.label == "Groq API Key"]
    assert len(key_inputs) == 1
    assert key_inputs[0].value == ""
    assert any("key remains hidden" in caption.value for caption in app.caption)
    del app
    gc.collect()


def test_streamlit_professional_profile_renders_verification_workflow(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    streamlit_temp = PROJECT_ROOT / ".streamlit_testing"
    streamlit_temp.mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(streamlit_temp))

    class WorkspaceTemporaryDirectory:
        def __init__(self, *args, **kwargs):
            self.name = str(streamlit_temp)

        def cleanup(self):
            pass

    monkeypatch.setattr(tempfile, "TemporaryDirectory", WorkspaceTemporaryDirectory)
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
    app.session_state["analysis_complete"] = True
    app.session_state["resume_profile"] = {
        "contact_info": {"name": "Test Candidate", "email": "test@example.com", "phone": None, "links": []},
        "experience": {"total_years": 3.0, "seniority_level": "Mid-Level"},
        "career_level": "Mid-Level",
        "career_stage": "Established Professional",
        "skills_by_category": {
            "Programming": [{
                "skill": "Python",
                "proficiency": 0.8,
                "proficiency_level": "Expert",
                "professional_years": 3.0,
                "evidence_confidence": 0.9,
                "evidence": [{"type": "employment", "role": "Engineer", "company": "Example", "date_range": "2023-2026"}],
            }]
        },
        "total_skills": 1,
        "skill_diversity": {"profile_type": "Specialist / Expert", "total_skills": 1, "num_categories": 1, "avg_skills_per_category": 1, "strongest_category": "Programming"},
        "employment_history": [{"role": "Engineer", "company": "Example", "start_date": "2023", "end_date": "Present", "duration_years": 3.0, "confidence": 0.9, "skills_used": ["Python"], "responsibilities": []}],
        "target_role_profiles": [{"target_role": "Data Scientist", "readiness_score": 72, "relevant_years": 3.0, "role_level": "Mid-Level", "matched_skills": ["Python"]}],
        "profile_completeness": {"score": 75, "missing_items": ["Add a phone number"]},
        "achievements": [],
        "strengths": ["Evidence-backed Python experience"],
        "recommendations": [],
        "profile_summary": "A verified test profile.",
    }
    app.session_state["matches"] = []
    app.session_state["roadmap"] = {}
    app.session_state["data_provenance"] = {}
    app.session_state["market_snapshot"] = {}
    app.session_state["market_history"] = []
    app.session_state["dependency_chain"] = {}
    app.session_state["scraped_jobs"] = []
    app.session_state["resume_text"] = "Test resume"

    app.run()

    assert not app.exception
    assert any(item.value == "Profile Completeness" for item in app.subheader)
    assert any(item.value == "Target-Role Readiness" for item in app.subheader)
    assert any(widget.label == "Total working years" for widget in app.number_input)
    assert any(widget.label == "Verified skills (comma separated)" for widget in app.text_area)
    assert any(
        button.label == "Save corrections and refresh analysis"
        for button in app.button
    )


def test_session_runtime_paths_are_isolated_and_reject_traversal(workspace_tmp_path):
    from utils.session_runtime import SessionRuntimePaths

    first = SessionRuntimePaths.create("session_aaaaaaaa", sessions_root=workspace_tmp_path)
    second = SessionRuntimePaths.create("session_bbbbbbbb", sessions_root=workspace_tmp_path)

    assert first.root != second.root
    assert first.resume_versions != second.resume_versions
    assert first.uploads.is_dir() and second.audio.is_dir()
    with pytest.raises(ValueError):
        SessionRuntimePaths.create("../escape", sessions_root=workspace_tmp_path)


def test_resume_version_history_is_isolated_by_storage_path(workspace_tmp_path):
    from core.resume_optimizer import ResumeVersionOptimizer

    profile = {"skills_by_category": {}, "experience": {"total_years": 1}}
    first = ResumeVersionOptimizer(workspace_tmp_path / "one" / "versions.json")
    second = ResumeVersionOptimizer(workspace_tmp_path / "two" / "versions.json")

    first.create_version(profile, "First")

    assert len(first.get_version_history()) == 1
    assert second.get_version_history() == []


def test_verified_market_snapshot_persists_only_in_selected_directory(workspace_tmp_path):
    from core.market_intelligence import MarketIntelligenceEngine

    engine = MarketIntelligenceEngine(workspace_tmp_path / "market")
    engine._matcher = types.SimpleNamespace(
        extract_known_skills=lambda text: ["Python", "Docker"],
        batch_filter_skills=lambda tokens, threshold=0.35: [],
        classify_category=lambda skill: "Programming",
    )
    jobs = [{
        "title": "Platform Engineer",
        "description": "Python Docker RM 8000",
        "is_synthetic": False,
    }]

    snapshot = engine.generate_market_snapshot(jobs, ["Platform Engineer"], "Malaysia")

    assert snapshot["data_quality"] == "verified_job_pages"
    assert snapshot["contains_synthetic"] is False
    assert snapshot["total_jobs"] == 1
    assert len(list((workspace_tmp_path / "market").glob("*.json"))) == 1


def test_salary_currency_and_values_follow_selected_location(workspace_tmp_path):
    from core.market_intelligence import MarketIntelligenceEngine

    engine = MarketIntelligenceEngine(workspace_tmp_path / "market")
    jobs = [{
        "title": "Engineer",
        "description": "Salary RM 5,000 - RM 10,000 monthly; global reference USD 120,000.",
    }]

    malaysia = engine.estimate_salary_signals(jobs, "Kuala Lumpur, Malaysia")
    singapore = engine.estimate_salary_signals(
        [{"description": "Compensation SGD 6,000 to SGD 9,000 and RM 20,000."}],
        "Singapore",
    )
    no_salary = engine.estimate_salary_signals([{"description": "Salary negotiable"}], "Malaysia")

    assert malaysia["currency"] == "MYR"
    assert malaysia["raw_values"] == [5000, 10000]
    assert malaysia["median"] == 7500
    assert singapore["currency"] == "SGD"
    assert singapore["raw_values"] == [6000, 9000]
    assert no_salary["currency"] == "MYR"
    assert no_salary["mentions"] == 0


def test_pdf_generation_produces_a_real_pdf():
    from utils.pdf_generator import create_resume_pdf

    pdf = create_resume_pdf({
        "contact_info": {"name": "Test Candidate", "email": "test@example.com"},
        "summary": "Platform engineer focused on reliable systems.",
        "skills": ["Python", "Docker"],
        "experience": [{
            "role": "Engineer",
            "company": "Example Corp",
            "description": ["Built a reliable deployment pipeline."],
        }],
    })

    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000


def test_interview_scoring_uses_measured_speech_metrics():
    from core.interview_scorer import InterviewScorer
    from core.speech_analyzer import SpeechAnalyzer

    transcript = " ".join(["delivered"] * 120)
    speech = SpeechAnalyzer().analyze(transcript, audio_duration_sec=60)
    result = InterviewScorer().score_answer(
        llm_scores={
            "content_relevance": 8,
            "technical_depth": 7,
            "communication_clarity": 8,
            "star_method_usage": 6,
            "specific_examples": 7,
        },
        speech_metrics=speech,
    )

    assert speech["words_per_minute"] == 120
    assert result["words_per_minute"] == 120
    assert 0 <= result["overall_score"] <= 100
    assert result["has_camera"] is False


def test_learning_roadmap_processes_llm_json_contract(monkeypatch):
    from core import learning_roadmap

    semantic_matcher = types.SimpleNamespace(
        classify_category=lambda skill: "Cloud & DevOps"
    )
    monkeypatch.setattr(learning_roadmap, "SemanticMatcher", lambda: semantic_matcher)
    monkeypatch.setattr(learning_roadmap, "GROQ_AVAILABLE", False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    response = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps({
            "roadmap": [{
                "skill": "Docker",
                "difficulty": "Low",
                "estimated_time": "2 weeks",
                "strategy_tip": "Reuse existing Linux knowledge.",
                "recommended_project": "Containerize an existing service.",
            }]
        })))]
    )
    completion_api = types.SimpleNamespace(create=lambda **kwargs: response)
    generator = learning_roadmap.LearningRoadmapGenerator()
    generator.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completion_api)
    )

    result = generator.create_personalized_roadmap(
        ["Docker"],
        {
            "career_level": "Mid-Level",
            "experience": {"total_years": 3},
            "skills_by_category": {"Programming": [{"skill": "Python"}]},
        },
    )

    resource = result["detailed_resources"][0]
    assert resource["skill"] == "Docker"
    assert resource["category"] == "Cloud & DevOps"
    assert resource["online_courses"]
    assert result["total_skills"] == 1


class _FakeResponse:
    def __init__(self, html, url="https://jobs.example/123", status_code=200):
        self.text = html
        self.url = url
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses) if isinstance(responses, (list, tuple)) else [responses]
        self.headers = {}
        self.calls = 0

    def get(self, *args, **kwargs):
        self.calls += 1
        response = self.responses[min(self.calls - 1, len(self.responses) - 1)]
        if isinstance(response, Exception):
            raise response
        return response


def _job_candidate(url="https://jobs.example/123", snippet=None):
    return {
        "title": "Platform Engineer",
        "company": "Unknown",
        "location": "Malaysia",
        "posted_date": "Unknown",
        "url": url,
        "source": "Example",
        "search_snippet": snippet or (
            "Platform Engineer role requiring Python, Docker, Kubernetes, cloud operations, "
            "monitoring, CI/CD, and three years of production engineering experience."
        ),
    }


def test_job_page_enrichment_requires_full_description_and_records_provenance():
    from core.job_scraper import MultiSourceJobScraper

    posting = {
        "@context": "https://schema.org",
        "@type": "JobPosting",
        "title": "Platform Engineer",
        "description": "<p>Build reliable Python and Kubernetes systems.</p>" * 12,
        "hiringOrganization": {"name": "Example Corp"},
        "jobLocation": {"address": {"addressLocality": "Kuala Lumpur", "addressCountry": "MY"}},
        "datePosted": "2026-07-01",
    }
    html = f'<script type="application/ld+json">{json.dumps(posting)}</script>'
    scraper = MultiSourceJobScraper(session=_FakeSession(_FakeResponse(html)))
    candidate = _job_candidate()

    enriched = scraper._enrich_job(candidate)

    assert enriched["title"] == "Platform Engineer"
    assert enriched["company"] == "Example Corp"
    assert enriched["data_quality"] == "verified_job_page"
    assert enriched["description_source"] == "schema_org_job_posting"
    assert enriched["partial_reason"] is None
    assert enriched["score_confidence"] == 1.0
    assert enriched["is_synthetic"] is False
    assert len(enriched["description"]) >= scraper.MIN_DESCRIPTION_CHARS


def test_snippet_only_page_is_rejected():
    from core.job_scraper import MultiSourceJobScraper

    scraper = MultiSourceJobScraper(
        session=_FakeSession(_FakeResponse("<main>Short search snippet</main>"))
    )
    candidate = {
        "title": "Role",
        "company": "Unknown",
        "location": "Malaysia",
        "posted_date": "Unknown",
        "url": "https://jobs.example/short",
        "source": "Example",
    }

    assert scraper._enrich_job(candidate) is None


@pytest.mark.parametrize("status", [403, 429])
def test_blocked_job_page_becomes_partial_candidate(status):
    from core.job_scraper import MultiSourceJobScraper

    session = _FakeSession(_FakeResponse("", status_code=status))
    scraper = MultiSourceJobScraper(session=session)
    candidate = _job_candidate()

    result = scraper._enrich_job(candidate)

    assert result["data_quality"] == "search_snippet_partial"
    assert result["description_source"] == "search_snippet"
    assert result["partial_reason"] == f"http_{status}"
    assert result["score_confidence"] == 0.5
    assert result["url"] == candidate["url"]
    assert session.calls == 1


def test_404_job_page_is_discarded_as_stale():
    from core.job_scraper import MultiSourceJobScraper

    scraper = MultiSourceJobScraper(_FakeSession(_FakeResponse("", status_code=404)))

    assert scraper._enrich_job(_job_candidate()) is None
    assert scraper._fetch_stats["stale"] == 1


@pytest.mark.parametrize(
    "responses,reason",
    [
        ([requests.Timeout("slow"), requests.Timeout("still slow")], "request_failed_after_retry"),
        ([_FakeResponse("", status_code=503), _FakeResponse("", status_code=503)], "http_503_after_retry"),
    ],
)
def test_transient_failure_retries_once_then_uses_partial(monkeypatch, responses, reason):
    from core.job_scraper import MultiSourceJobScraper

    monkeypatch.setattr("core.job_scraper.time.sleep", lambda _seconds: None)
    session = _FakeSession(responses)
    result = MultiSourceJobScraper(session)._enrich_job(_job_candidate())

    assert session.calls == 2
    assert result["data_quality"] == "search_snippet_partial"
    assert result["partial_reason"] == reason


def test_domain_circuit_breaker_prevents_repeated_blocked_requests():
    from core.job_scraper import MultiSourceJobScraper

    session = _FakeSession(_FakeResponse("", status_code=429))
    scraper = MultiSourceJobScraper(session)

    first = scraper._enrich_job(_job_candidate("https://www.linkedin.com/jobs/view/1"))
    second = scraper._enrich_job(_job_candidate("https://my.linkedin.com/jobs/view/2"))

    assert session.calls == 1
    assert first["partial_reason"] == "http_429"
    assert second["partial_reason"] == "domain_circuit_open_after_http_429"


def test_short_blocked_snippet_is_rejected():
    from core.job_scraper import MultiSourceJobScraper

    scraper = MultiSourceJobScraper(_FakeSession(_FakeResponse("", status_code=403)))

    assert scraper._enrich_job(_job_candidate(snippet="Too short")) is None


def test_search_keeps_partial_jobs_without_generating_demo(monkeypatch, caplog):
    from core.job_scraper import MultiSourceJobScraper

    scraper = MultiSourceJobScraper(_FakeSession(_FakeResponse("", status_code=403)))
    candidate = _job_candidate("https://malaysia.indeed.com/viewjob?jk=123")
    monkeypatch.setattr(scraper, "search_linkedin_via_dork", lambda *args: [candidate])
    monkeypatch.setattr(scraper, "search_jobstreet_via_dork", lambda *args: [])
    monkeypatch.setattr(scraper, "search_indeed_via_dork", lambda *args: [])
    monkeypatch.setattr(scraper, "search_glassdoor_via_dork", lambda *args: [])

    with caplog.at_level(logging.INFO, logger="app_logger"):
        jobs = scraper.search_all_sources(["Engineer"], "Malaysia", max_jobs=5)

    assert len(jobs) == 1
    assert jobs[0]["data_quality"] == "search_snippet_partial"
    assert not jobs[0]["is_synthetic"]
    summaries = [record.message for record in caplog.records if "Job acquisition summary" in record.message]
    assert len(summaries) == 1
    assert "partial=1" in summaries[0]
    assert not any("Skipping inaccessible job page" in record.message for record in caplog.records)


def test_search_generates_demo_only_when_verified_and_partial_are_empty(monkeypatch):
    from core.job_scraper import MultiSourceJobScraper

    scraper = MultiSourceJobScraper()
    monkeypatch.setattr(scraper, "search_linkedin_via_dork", lambda *args: [])
    monkeypatch.setattr(scraper, "search_jobstreet_via_dork", lambda *args: [])
    monkeypatch.setattr(scraper, "search_indeed_via_dork", lambda *args: [])
    monkeypatch.setattr(scraper, "search_glassdoor_via_dork", lambda *args: [])

    jobs = scraper.search_all_sources(["Engineer"], "Malaysia", max_jobs=2)

    assert jobs
    assert all(job["data_quality"] == "synthetic_demo" for job in jobs)


def test_search_prefers_verified_jobs_before_partial_jobs(monkeypatch):
    from core.job_scraper import MultiSourceJobScraper

    scraper = MultiSourceJobScraper()
    candidates = [
        _job_candidate("https://jobs.example/partial"),
        _job_candidate("https://jobs.example/verified-1"),
        _job_candidate("https://jobs.example/verified-2"),
    ]
    monkeypatch.setattr(scraper, "search_linkedin_via_dork", lambda *args: candidates)
    monkeypatch.setattr(scraper, "search_jobstreet_via_dork", lambda *args: [])
    monkeypatch.setattr(scraper, "search_indeed_via_dork", lambda *args: [])
    monkeypatch.setattr(scraper, "search_glassdoor_via_dork", lambda *args: [])

    def enrich(candidate):
        quality = "search_snippet_partial" if candidate["url"].endswith("partial") else "verified_job_page"
        return {**candidate, "description": candidate["search_snippet"], "data_quality": quality}

    monkeypatch.setattr(scraper, "_enrich_job", enrich)

    jobs = scraper.search_all_sources(["Engineer"], "Malaysia", max_jobs=3)

    assert [job["data_quality"] for job in jobs] == [
        "verified_job_page",
        "verified_job_page",
        "search_snippet_partial",
    ]


def test_partial_job_match_score_is_capped(monkeypatch):
    from core import job_matcher

    class HighSimilarityMatcher:
        def extract_known_skills(self, text):
            return ["Python"]

        def batch_filter_skills(self, candidates, threshold=0.45):
            return ["Python"]

        def normalize_skill(self, skill):
            return skill

        def find_best_match(self, query, options, threshold=0.70):
            return (options[0], 1.0) if options else (None, 0.0)

        def get_similarity(self, left, right):
            return 1.0

    monkeypatch.setattr(job_matcher, "SemanticMatcher", HighSimilarityMatcher)
    matcher = job_matcher.IntelligentJobMatcher()
    result = matcher.match_with_intelligent_insights(
        {
            "skills_by_category": {"Programming": [{"skill": "Python"}]},
            "experience": {"total_years": 5},
            "career_level": "Senior",
        },
        {
            "title": "Python Engineer",
            "company": "Unknown",
            "description": "Python role with five years experience",
            "data_quality": "search_snippet_partial",
            "description_source": "search_snippet",
            "partial_reason": "http_429",
        },
    )

    assert result["overall_score"] == 0.60
    assert result["match_quality"] == "Good"
    assert result["score_confidence"] == 0.5
    assert result["score_capped"] is True
    assert result["partial_reason"] == "http_429"


def test_synthetic_jobs_are_unmistakably_labelled_and_role_specific():
    from core.job_scraper import MultiSourceJobScraper

    jobs = MultiSourceJobScraper().generate_synthetic_jobs(
        ["Data Scientist", "Machine Learning Engineer"], "Malaysia"
    )

    assert all(job["is_synthetic"] for job in jobs)
    assert all(job["data_quality"] == "synthetic_demo" for job in jobs)
    assert all(job["title"].startswith("DEMO:") for job in jobs)
    assert all(job["url"] == "" for job in jobs)
    assert jobs[0]["description"] != jobs[1]["description"]


def test_pipeline_excludes_synthetic_jobs_from_market_history(monkeypatch, workspace_tmp_path):
    from core import pipeline as pipeline_module

    synthetic_job = {
        "title": "DEMO: Engineer",
        "company": "Synthetic Example (Not a Real Employer)",
        "description": "Python SQL Docker",
        "is_synthetic": True,
        "data_quality": "synthetic_demo",
    }
    profile = {"skills_by_category": {}, "experience": {"total_years": 1}}

    monkeypatch.setattr(pipeline_module.ResumeParser, "extract_text", lambda path: "resume text")
    monkeypatch.setattr(
        pipeline_module,
        "UltraIntelligentResumeAnalyzer",
        lambda: types.SimpleNamespace(
            analyze_resume=lambda text: profile,
            build_target_role_profiles=lambda profile, keywords: [],
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "ResumeVersionOptimizer",
        lambda storage_path=None: types.SimpleNamespace(
            create_version=lambda *args, **kwargs: {"version_id": "v1"},
            score_version=lambda *args, **kwargs: {},
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "MultiSourceJobScraper",
        lambda: types.SimpleNamespace(search_all_sources=lambda *args, **kwargs: [synthetic_job]),
    )
    monkeypatch.setattr(
        pipeline_module,
        "IntelligentJobMatcher",
        lambda: types.SimpleNamespace(
            match_with_intelligent_insights=lambda profile, job: {
                "overall_score": 0.5,
                "skill_match": {"missing_required": []},
                "is_synthetic": True,
            }
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "SkillGapAnalyzer",
        lambda: types.SimpleNamespace(
            analyze_gaps=lambda *args: {
                "critical_gaps": [],
                "medium_priority_gaps": [],
                "detailed_analysis": [],
            }
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "LearningRoadmapGenerator",
        lambda api_key=None: types.SimpleNamespace(create_personalized_roadmap=lambda **kwargs: {}),
    )
    monkeypatch.setattr(
        pipeline_module,
        "SkillDependencyResolver",
        lambda: types.SimpleNamespace(build_dependency_chain=lambda **kwargs: {}),
    )
    monkeypatch.setattr(
        pipeline_module,
        "ReportVisualizer",
        lambda output_dir: types.SimpleNamespace(
            generate_skill_radar=lambda *args: None,
            generate_market_wordcloud=lambda *args: pytest.fail("demo jobs reached market chart"),
        ),
    )

    result = pipeline_module.CareerAnalysisPipeline(
        output_dir=workspace_tmp_path / "output",
        resume_versions_path=workspace_tmp_path / "versions.json",
        market_snapshots_dir=workspace_tmp_path / "snapshots",
    ).run_resume_market_analysis(Path("resume.txt"), ["Engineer"], "Malaysia")

    assert result["data_provenance"] == {
        "verified_jobs": 0,
        "partial_jobs": 0,
        "synthetic_jobs": 1,
    }
    assert result["market_snapshot"]["data_quality"] == "no_verified_jobs"
    assert result["market_history"] == []
    assert not (workspace_tmp_path / "snapshots").exists()


def test_pipeline_ranks_verified_first_and_excludes_partial_from_market(
    monkeypatch, workspace_tmp_path
):
    from core import pipeline as pipeline_module

    verified = {
        "title": "Verified Engineer",
        "description": "Python Docker",
        "data_quality": "verified_job_page",
        "is_synthetic": False,
    }
    partial = {
        "title": "Partial Engineer",
        "description": "Python Kubernetes",
        "data_quality": "search_snippet_partial",
        "is_synthetic": False,
    }
    market_inputs = []
    wordcloud_inputs = []
    profile = {"skills_by_category": {}, "experience": {"total_years": 1}}

    monkeypatch.setattr(pipeline_module.ResumeParser, "extract_text", lambda path: "resume text")
    monkeypatch.setattr(
        pipeline_module,
        "UltraIntelligentResumeAnalyzer",
        lambda: types.SimpleNamespace(
            analyze_resume=lambda text: profile,
            build_target_role_profiles=lambda profile, keywords: [],
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "ResumeVersionOptimizer",
        lambda storage_path=None: types.SimpleNamespace(
            create_version=lambda *args, **kwargs: {"version_id": "v1"},
            score_version=lambda *args, **kwargs: {},
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "MultiSourceJobScraper",
        lambda: types.SimpleNamespace(search_all_sources=lambda *args, **kwargs: [partial, verified]),
    )
    monkeypatch.setattr(
        pipeline_module,
        "IntelligentJobMatcher",
        lambda: types.SimpleNamespace(
            match_with_intelligent_insights=lambda profile, job: {
                "job_title": job["title"],
                "overall_score": 0.60 if job is partial else 0.20,
                "data_quality": job["data_quality"],
                "skill_match": {"missing_required": []},
            }
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "SkillGapAnalyzer",
        lambda: types.SimpleNamespace(
            analyze_gaps=lambda *args: {
                "critical_gaps": [],
                "medium_priority_gaps": [],
                "detailed_analysis": [],
            }
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "LearningRoadmapGenerator",
        lambda api_key=None: types.SimpleNamespace(create_personalized_roadmap=lambda **kwargs: {}),
    )
    monkeypatch.setattr(
        pipeline_module,
        "SkillDependencyResolver",
        lambda: types.SimpleNamespace(build_dependency_chain=lambda **kwargs: {}),
    )
    monkeypatch.setattr(
        pipeline_module,
        "MarketIntelligenceEngine",
        lambda snapshots_dir=None: types.SimpleNamespace(
            generate_market_snapshot=lambda jobs, *args: market_inputs.append(list(jobs)) or {
                "data_quality": "verified_job_pages"
            },
            load_historical_snapshots=lambda *args: [],
        ),
    )
    monkeypatch.setattr(
        pipeline_module,
        "ReportVisualizer",
        lambda output_dir: types.SimpleNamespace(
            generate_skill_radar=lambda *args: None,
            generate_market_wordcloud=lambda jobs: wordcloud_inputs.append(list(jobs)),
        ),
    )

    result = pipeline_module.CareerAnalysisPipeline(
        output_dir=workspace_tmp_path / "output",
        resume_versions_path=workspace_tmp_path / "versions.json",
        market_snapshots_dir=workspace_tmp_path / "snapshots",
    ).run_resume_market_analysis(Path("resume.txt"), ["Engineer"], "Malaysia")

    assert [match["job_title"] for match in result["matches"]] == [
        "Verified Engineer",
        "Partial Engineer",
    ]
    assert result["data_provenance"] == {
        "verified_jobs": 1,
        "partial_jobs": 1,
        "synthetic_jobs": 0,
    }
    assert market_inputs == [[verified]]
    assert wordcloud_inputs == [[verified]]


def test_camera_detection_rejects_mediapipe_without_solutions(monkeypatch):
    from core import camera_analyzer

    fake_mediapipe = types.ModuleType("mediapipe")
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe)
    monkeypatch.setattr(camera_analyzer, "CAMERA_AVAILABLE", None)
    monkeypatch.setattr(camera_analyzer, "CAMERA_UNAVAILABLE_REASON", "")

    assert camera_analyzer.is_camera_available() is False
    assert "does not provide" in camera_analyzer.CAMERA_UNAVAILABLE_REASON


def test_console_encoding_configuration_reconfigures_both_streams(monkeypatch):
    from utils import helpers

    class FakeStream:
        def __init__(self):
            self.calls = []

        def reconfigure(self, **kwargs):
            self.calls.append(kwargs)

    stdout = FakeStream()
    stderr = FakeStream()
    monkeypatch.setattr(helpers.sys, "stdout", stdout)
    monkeypatch.setattr(helpers.sys, "stderr", stderr)

    helpers.configure_console_encoding()

    assert stdout.calls == [{"encoding": "utf-8", "errors": "replace"}]
    assert stderr.calls == [{"encoding": "utf-8", "errors": "replace"}]
