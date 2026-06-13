# CareerCompass AI

### Intelligent Resume & Market Gap Analyzer · AI Mock Interviewer · Agentic Career Document Writer

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-ff4b4b.svg?style=for-the-badge&logo=streamlit&logoColor=white)
![Llama 3.3](https://img.shields.io/badge/Llama%203.3%2070B-Groq-purple?style=for-the-badge)
![LangGraph](https://img.shields.io/badge/Agentic-LangGraph-orange?style=for-the-badge)
![MediaPipe](https://img.shields.io/badge/Computer%20Vision-MediaPipe-brightgreen?style=for-the-badge)
![Whisper](https://img.shields.io/badge/Speech-Whisper%20V3-lightblue?style=for-the-badge)
![Sentence Transformers](https://img.shields.io/badge/Embeddings-SentenceTransformers-yellow?style=for-the-badge)

**[Product Tour](#product-tour) · [Feature Highlights](#feature-highlights) · [Quick Start](#-quick-start) · [Architecture](#how-it-works-pipeline) · [Tests](#run-tests) · [Engineering Notes](#quality--engineering-notes)**

</div>

---

## Project Snapshot

CareerCompass AI is a local-first Streamlit platform that turns a resume into a market-aware career plan. It parses a candidate profile, scans job listings, ranks job fit with taxonomy-first semantic matching, identifies skill gaps, builds a learning roadmap, generates tailored application documents, and runs voice-based mock interviews with scoring.

**Project status:** Portfolio-ready local AI application. Core workflow is orchestrated through `core/pipeline.py`; LLM features use Groq, skill intelligence uses `sentence-transformers`, and agentic document generation uses LangGraph/LangChain.

## What It Does

| Capability | User Outcome |
|---|---|
| Resume intelligence | Extracts contact info, validated skills, proficiency signals, achievements, seniority, and recommendations. |
| Market scan | Searches public job sources and falls back to synthetic templates when scraping returns no jobs. |
| Semantic job matching | Scores roles using skills, title similarity, and experience fit with transparent score breakdowns. |
| Gap analysis | Clusters missing skills, weights them by market frequency and domain, and prioritizes what to learn next. |
| Learning roadmap | Converts gaps into dependency-aware learning paths with projects and resource links. |
| Mock interview | Uses Groq + Whisper + EdgeTTS/gTTS with optional camera analytics for interview practice and scoring. |
| Career documents | Tailors resumes and creates company-aware cover letters through LLM and LangGraph workflows. |

## Why This Project Stands Out

- **End-to-end career workflow:** It covers analysis, matching, gap diagnosis, upskilling, documents, and interview practice in one app.
- **Multimodal AI experience:** Text, voice, speech analytics, and optional webcam feedback are combined into an interactive interview simulator.
- **Market-aware recommendations:** The system uses live job signals and fallback templates instead of giving generic resume advice.
- **Engineering depth:** Shared pipeline orchestration, taxonomy-first matching, lazy model loading, runtime artifact hygiene, and tests make the project more than a UI demo.
- **Recruiter-visible product polish:** Screenshots, dashboards, reports, cover letters, PDFs, and score explanations make the output tangible.

## Feature Highlights

### Resume & Profile Analysis
- Validates skills with curated taxonomy, aliases, regex heuristics, and semantic similarity.
- Estimates proficiency from surrounding resume context such as years, seniority words, and project verbs.
- Extracts achievements, digital presence, experience timeline, career level, strengths, and recommendations.

### Market Intelligence & Job Matching
- Searches LinkedIn, JobStreet, Indeed, and Glassdoor through DuckDuckGo dorking.
- Uses synthetic job templates if live scraping is empty.
- Scores jobs with `skills` 60%, `title` 20%, and `experience` 20%.
- Returns matched skills, missing skills, score breakdowns, action items, and market gap severity.

### Roadmap, Documents & Interview Practice
- Builds prerequisite-aware learning paths from `data/skill_ontology.py`.
- Generates transfer-learning roadmap advice with deterministic fallback resources.
- Tailors resumes into ATS-oriented PDFs and writes researched cover letters.
- Runs voice mock interviews with LLM scoring, speech metrics, and optional camera posture/eye-contact signals.

## Product Tour

### Dashboard — Professional Profile View
![Dashboard](assets/dashboard.png)
A recruiter-style overview of extracted profile signals, strengths, recommendations, and analysis status.

### Resume Analysis — Skills & Strengths
![Resume Analysis](assets/resume_analysis.png)
Taxonomy-first skill extraction groups validated skills by domain and estimates proficiency from resume context.

### Job Matching — Ranked Opportunities
![Job Matching](assets/job_match.png)
Each job gets a weighted match score with matched skills, missing requirements, and recommended next actions.

### Learning Roadmap — Personalized Curriculum
![Learning Roadmap](assets/roadmap.png)
The roadmap converts market gaps into a prioritized learning path with dependencies, projects, and resource links.

### AI Cover Letter Writer
![Cover Letter](assets/letter.png)
The LangGraph cover-letter flow researches company context before drafting a targeted application letter.

### Mock Interviewer — Session Setup
![Interviewer Setup](assets/interviewer.png)
Interview sessions can be tuned by target role, focus area, and difficulty level.

![Interview Preview](assets/interviewer_2.png)
The interviewer combines text, voice, scoring, and sample-answer feedback in one practice workflow.

### Mock Interviewer — Live Session
![Live Interview](assets/start_interview.png)
Voice answers are transcribed, evaluated, scored, and summarized into an end-of-session report.

## 🚀 Quick Start

### Prerequisites
- **Python 3.10+**
- **Groq API Key** (free at [console.groq.com](https://console.groq.com)) for LLM features
- **Microphone** for mock interview feature
- **Webcam** (optional, for body language scoring)

Without `GROQ_API_KEY`, some deterministic/fallback paths can still run, but roadmap generation, resume tailoring, cover letters, transcription, and interview questions require Groq access.

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yixin16/CareerCompass-AI-Intelligent-Resume---Market-Gap-Analyzer.git
cd CareerCompass-AI-Intelligent-Resume---Market-Gap-Analyzer

# 2. Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Set your Groq API key
# Option A — .env file (recommended)
echo "GROQ_API_KEY=gsk_your_key_here" > .env

# Option B — Environment variable
set GROQ_API_KEY=gsk_your_key_here      # Windows CMD
export GROQ_API_KEY=gsk_your_key_here   # macOS/Linux

```

### Run Web App

```bash
streamlit run app.py
```

> App opens at **http://localhost:8501**

### Run CLI

```bash
# Place your resume in sample_data/resumes/
# Edit config.py to set your JOB_SEARCH_KEYWORDS and JOB_SEARCH_LOCATION

python main.py

# All outputs saved to output/
```

### Run Tests

```bash
pytest -q
```

The lightweight tests use dummy semantic matchers, so they do not download or load the transformer model.

---

## 📖 Usage Guide

### Step 1 — Upload & Analyse Resume
1. In the sidebar, enter your **Groq API Key** (auto-loaded from `.env` if set)
2. Upload your resume (PDF, DOCX, or TXT)
3. Set your **Job Keywords** (e.g., `Data Scientist, ML Engineer`) and **Location**
4. Click **🚀 Run Analysis**
5. View your AI-generated professional profile summary, skill distribution, strengths, and recommendations

### Step 2 — Explore Market Intelligence (Tab: 📊 Market Analysis)
- **Skill Radar Chart** — Visual breakdown of your skills by category
- **Market Keyword Word Cloud** — Trending skills employers are seeking right now

### Step 3 — Review Job Matches (Tab: 💼 Job Matches)
- Browse ranked job opportunities with match scores
- See exactly which skills you have and which are missing per job
- **AI Resume Tailor** — Select any job → click "✨ Generate Tailored Resume PDF" → download ATS-optimised resume

### Step 4 — Build Your Learning Path (Tab: 🎓 Learning Roadmap)
- Each missing skill has an expandable panel with:
  - Learning strategy leveraging your existing skills
  - A specific hands-on project idea
  - Difficulty rating and estimated time
  - Direct links to documentation, YouTube, LeetCode/Kaggle

### Step 5 — Generate AI Cover Letter (Tab: ✍️ AI Cover Letter)
1. Select your target job
2. Click **"✨ Draft Cover Letter (Agentic Mode)"**
3. AI researches the company online first, then writes a personalised letter
4. Edit in the text area and download as `.txt`

### Step 6 — Practice Mock Interview (Tab: 🎤 Mock Interview)

**Configuration:**
| Setting | Options |
|---|---|
| **Target Position** | Any matched job or generic "AI Engineer" |
| **Interview Focus** | ⚖️ Balanced · 💬 Behavioral · 💻 Technical |
| **Difficulty Level** | 🌱 Entry · 🚀 Mid · ⭐ Senior · 👑 Staff |

**Interview Flow:**
```
① Start Session → AI greets you (voice)
② AI asks question (voice + text displayed)
③ Click 🎤 Record → speak your answer
④ Whisper transcribes → Llama evaluates → EdgeTTS responds
⑤ See real-time score + sample answer
⑥ Repeat for 5–10 questions
⑦ End Session → View full performance report (A–F grade)
```

---

## 🛠️ Tech Stack

| Layer | Technology | Version | Why This Choice |
|---|---|---|---|
| **LLM** | Llama 3.3 70B via Groq | Latest | 300+ tok/s, JSON mode, free tier |
| **Embeddings** | all-MiniLM-L6-v2 | — | Local inference, 384-dim, 20ms/batch |
| **Orchestration** | LangGraph + LangChain | — | Stateful multi-agent pipelines |
| **Speech-to-Text** | Whisper Large V3 Turbo | — | 8× faster than Whisper base |
| **Text-to-Speech** | Edge-TTS (+ gTTS fallback) | — | Neural voice quality, zero cost |
| **Computer Vision** | MediaPipe + OpenCV | ≥ 0.10 | Real-time landmark tracking |
| **Vector Similarity** | sentence-transformers cosine similarity | — | Local semantic matching with taxonomy-first shortcuts |
| **Web Scraping** | DuckDuckGo Search + requests | — | Anti-bot resilient, no API key needed |
| **PDF Processing** | pdfminer.six + xhtml2pdf | — | Text extraction + PDF generation |
| **Frontend** | Streamlit + streamlit-webrtc | ≥ 1.40 | Session state, file upload, WebRTC |
| **Charts** | Plotly + Matplotlib + WordCloud | — | Interactive visuals |
| **Config** | python-dotenv | — | Secure API key management |

---

##  How It Works: Pipeline

> This is the full end-to-end data journey — from raw resume file to personalized output.

```
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 1 │ Resume Ingestion                                              │
│  INPUT   │ PDF / DOCX / TXT file                                         │
│  MODULE  │ core/resume_parser.py                                         │
│  OUTPUT  │ Cleaned raw text string                                        │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 2 │ AI Profile Construction                                       │
│  INPUT   │ Raw resume text                                               │
│  MODULE  │ core/resume_analyzer.py + core/semantic_matcher.py           │
│  OUTPUT  │ Structured JSON candidate profile (skills, exp, contact…)    │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 3 │ Live Job Market Scan                                          │
│  INPUT   │ Job title keywords + location                                 │
│  MODULE  │ core/job_scraper.py                                           │
│  OUTPUT  │ List of job dictionaries (title, description, URL, source)   │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 4 │ Semantic Job Matching                                         │
│  INPUT   │ Candidate profile + scraped job list                         │
│  MODULE  │ core/job_matcher.py + core/semantic_matcher.py               │
│  OUTPUT  │ Ranked matches with scores, matched/missing skill lists      │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 5 │ Skill Gap Analysis                                            │
│  INPUT   │ Aggregated missing skills from all match results             │
│  MODULE  │ core/gap_analyzer.py                                          │
│  OUTPUT  │ Prioritised gaps: critical / medium / low-priority          │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 6 │ Transfer Learning Roadmap Generation                         │
│  INPUT   │ Top gaps + candidate profile                                 │
│  MODULE  │ core/learning_roadmap.py + Llama 3.3 via Groq               │
│  OUTPUT  │ Week-by-week curriculum with projects + curated links        │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 7 │ AI Mock Interview Simulation                                  │
│  INPUT   │ Voice (microphone) + optional webcam feed                   │
│  MODULES │ core/interviewer.py · speech_analyzer.py · interview_scorer  │
│          │ core/camera_stream.py · camera_analyzer.py                   │
│  OUTPUT  │ Real-time Q&A + performance score (0–100, A–F grade)        │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 8 │ Resume Tailoring & Cover Letter Generation                   │
│  INPUT   │ Candidate profile + target job description                   │
│  MODULES │ core/resume_tailor.py · core/agent_graph.py (LangGraph)     │
│  OUTPUT  │ ATS-optimised PDF resume + personalised cover letter .txt   │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  STAGE 9 │ Reporting & Visualisation                                     │
│  INPUT   │ All analysis data                                            │
│  MODULES │ utils/report_generator.py · visualizer.py · pdf_generator   │
│  OUTPUT  │ Radar chart · word cloud · CSV/JSON/PDF reports             │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🏗️ System Architecture

```mermaid
graph TB
    subgraph "📥 Ingestion Layer"
        A["Resume (PDF/DOCX/TXT)"] -->|"pdfminer / python-docx"| B["Raw Text"]
        B -->|"Taxonomy + Regex"| C["Structured Profile JSON"]
        C -->|"Taxonomy + SentenceTransformer"| D["Canonical Skills + Embeddings"]
        E["Job Keywords + Location"] -->|"DuckDuckGo Dorking"| F["Live Job Listings"]
        F -->|"Snippet Extraction"| G["Job Requirement Texts"]
        G -->|"Batch Embedding"| H["Market Vectors"]
    end

    subgraph " Intelligence Engine"
        D --> I["Cosine Similarity"]
        H --> I
        I -->|"Skill × Experience × Title"| J["Weighted Match Scores"]
        J -->|"Aggregate Missing Skills"| K["Gap Frequency Counter"]
        K -->|"× Domain Weight"| L["Severity Scores"]
        L -->|"Threshold split"| M["Critical / Medium / Low Gaps"]
    end

    subgraph " Agentic Layer"
        M -->|"Llama 3.3 70B + Transfer Learning"| N["Personalised Roadmap"]
        J -->|"Llama 3.3 STAR Rewrite"| O["Tailored Resume PDF"]
        P["Company Name"] -->|"LangGraph: Research Node"| Q["Company Intel"]
        Q -->|"LangGraph: Writing Node"| R["Cover Letter .txt"]
    end

    subgraph "🎤 Interaction Layer"
        S["Microphone Input"] -->|"Whisper Large V3 Turbo"| T["Transcript"]
        U["Webcam (Optional)"] -->|"MediaPipe + OpenCV"| V["Posture / Eye Contact"]
        T --> W["Llama 3.3 Interviewer"]
        V --> W
        W -->|"EdgeTTS / gTTS"| X["AI Voice Response"]
        W --> Y["Answer Score (0–100)"]
    end

    subgraph " Output Layer"
        N --> Z["Streamlit Dashboard"]
        O --> Z
        R --> Z
        Y --> Z
    end

    style I fill:#e1f5ff,stroke:#0288d1
    style W fill:#f3e5f5,stroke:#7b1fa2
    style L fill:#fff3e0,stroke:#f57c00
```

---

## 📂 Project Structure

```
CareerCompass-AI/
│
├── 📄 app.py                      │ Streamlit web dashboard (main entry for UI)
├── 📄 main.py                     │ CLI pipeline (headless / batch mode)
├── 📄 config.py                   │ All configs: paths, weights, keywords, thresholds
├── 📄 requirements.txt            │ Python dependencies
├── 📄 .env                        │ API keys (gitignored)
│
├── 📁 core/                       │ Core AI & business logic
│   ├── pipeline.py                │   Shared resume→market analysis orchestrator
│   ├── resume_parser.py           │   PDF/DOCX/TXT text extraction
│   ├── resume_analyzer.py         │   Full profile construction (skills, exp, achievements)
│   ├── semantic_matcher.py        │   Skill taxonomy + lazy embedding matcher
│   ├── job_scraper.py             │   Multi-platform DuckDuckGo dorking scraper
│   ├── job_matcher.py             │   Weighted cosine similarity job ranker
│   ├── gap_analyzer.py            │   Gap clustering, severity scoring, triage
│   ├── learning_roadmap.py        │   Transfer-learning curriculum generator (Llama 3.3)
│   ├── cover_letter_generator.py  │   Standalone cover letter writer (Groq)
│   ├── resume_tailor.py           │   STAR-method ATS resume rewriter (Llama 3.3)
│   ├── agent_graph.py             │   LangGraph 2-node agentic cover letter workflow
│   ├── interviewer.py             │   Mock interviewer: LLM questions + TTS audio
│   ├── speech_analyzer.py         │   Pure-Python speech metrics (WPM, fillers, STAR)
│   ├── interview_scorer.py        │   Unified A–F performance scoring engine
│   ├── camera_analyzer.py         │   MediaPipe frame-level body language analysis
│   ├── camera_stream.py           │   WebRTC video processor bridge for Streamlit
│   ├── market_intelligence.py     │   Skill demand, trend, and salary analytics
│   ├── skill_graph.py             │   Learning dependency graph resolver
│   └── resume_optimizer.py        │   Resume version history and score deltas
│
├── 📁 utils/                      │ Shared helpers
│   ├── logger.py                  │   Structured file + console logger
│   ├── helpers.py                 │   Banner printer, summary display
│   ├── visualizer.py              │   Skill radar chart + market word cloud
│   ├── report_generator.py        │   CSV / JSON / Markdown report builder
│   └── pdf_generator.py           │   HTML → PDF converter for tailored resume
│
├── 📁 data/                       │ Static source data + ignored runtime snapshots
│   ├── skill_categories.py        │   Validated skill taxonomy and aliases
│   ├── skill_ontology.py          │   Skill prerequisites and learning estimates
│   └── job_templates.py           │   Fallback synthetic job structures
│
├── 📁 sample_data/resumes/        │ Place your resume here (CLI mode)
├── 📁 runtime/                    │ Ignored local uploads and generated interview audio
├── 📁 output/                     │ Ignored auto-generated reports and charts
├── 📁 logs/                       │ Ignored structured application logs
├── 📁 tests/                      │ Pytest coverage for core behavior
└── 📁 assets/                     │ Screenshots for README
```

---

## Quality & Engineering Notes

- **Shared orchestration:** `core/pipeline.py` centralizes the resume-to-market workflow so Streamlit and CLI paths use the same analysis logic.
- **Taxonomy-first matching:** `core/semantic_matcher.py` normalizes known skills and aliases before falling back to embedding similarity.
- **Lazy ML loading:** `sentence-transformers` and `torch` are imported only when `SemanticMatcher()` is instantiated, keeping tests and lightweight imports fast.
- **Deterministic tests:** `tests/` uses dummy semantic matchers, so `pytest -q` validates core behavior without downloading the transformer model.
- **Runtime hygiene:** uploads, generated audio, logs, reports, snapshots, and resume-version history are kept in ignored runtime paths unless intentionally committed.

## Privacy & Data Handling

CareerCompass AI is designed as a local-first Streamlit project.

| Data | Where it goes | Notes |
|---|---|---|
| Uploaded resumes | `runtime/temp_uploads/` | Local runtime folder, ignored by git. |
| Generated interview audio | `runtime/audio/` | Local generated files, ignored by git. |
| Reports and charts | `output/` | Local exports, ignored by git. |
| Logs | `logs/` | Local diagnostics, ignored by git. |
| Market snapshots and resume versions | `data/market_snapshots/`, `data/resume_versions.json` | Runtime history, ignored by git. |
| LLM requests | Groq API | Required for LLM features; avoid submitting sensitive resumes to hosted APIs unless appropriate for your use case. |

The static files under `data/` such as `skill_categories.py`, `skill_ontology.py`, and `job_templates.py` are source data and should remain versioned.

## Common Issues

| Symptom | Likely Cause | Fix |
|---|---|---|
| App asks for an API key | `GROQ_API_KEY` is missing | Add it to `.env`, Streamlit secrets, or the sidebar input. |
| First analysis is slow | First transformer model load/download | Let the first run finish; later calls reuse the lazy singleton. |
| No real jobs found | DuckDuckGo or job sites returned sparse results | Broaden keywords/location or rely on the synthetic fallback templates. |
| Camera tab is unavailable | Optional WebRTC/MediaPipe dependencies missing | Install `mediapipe`, `opencv-python-headless`, and `streamlit-webrtc`. |
| PDF export is blank | `xhtml2pdf` failed to render malformed generated content | Retry tailoring or inspect the generated profile structure. |

## Module-by-Module Breakdown

### `core/resume_parser.py` — File Ingestion
**Role:** Converts raw document files into clean plain text.

| Step | Action |
|---|---|
| 1 | Detect file extension (`.pdf`, `.docx`, `.txt`) |
| 2 | Extract text with `pdfminer.six` (PDF) or `python-docx` (DOCX) |
| 3 | Strip null chars, collapse excess whitespace with regex |
| 4 | Return cleaned string ready for NLP |

---

### `core/semantic_matcher.py` — The AI Brain (Singleton)
**Role:** Provides taxonomy-first skill normalisation plus vector-based operations through a lazy singleton.

```python
# Loaded lazily on first SemanticMatcher() instantiation
model = SentenceTransformer('all-MiniLM-L6-v2')  # 384-dim embeddings

# Pre-computes anchor embeddings for 5 categories:
# Programming · Data & AI · Web & UI · Cloud & DevOps · Soft Skills

# Key methods:
batch_filter_skills(candidates)       # Matrix multiply vs. 10 "skill" anchors
batch_classify_categories(skills)     # Assigns each skill to a category
find_best_match(query, options)       # 1-to-N semantic match with threshold
get_similarity(text1, text2)          # Pairwise cosine score (0.0–1.0)
```

**Why a lazy Singleton?** Importing and loading the transformer model is expensive. The model and ML dependencies are loaded only when `SemanticMatcher()` is instantiated, then reused across modules (`resume_analyzer`, `job_matcher`, `gap_analyzer`).

---

### `core/resume_analyzer.py` — Profile Constructor
**Role:** Builds a comprehensive 360° candidate profile from raw resume text.

**Processing Pipeline:**
1. **`_extract_contact_info()`** — Best-effort name extraction plus regex for email, phone, LinkedIn/GitHub URLs
2. **`extract_skills_dynamically()`**:
   - Extracts known skills first from `data/skill_categories.py` and `data/skill_ontology.py`
   - Normalises aliases such as `Amazon Web Services` → `AWS`, `React.js` → `React`, `sklearn` → `Scikit-Learn`
   - Uses regex as a broader candidate net, then `batch_filter_skills()` validates unknown candidates with semantic threshold ≥ 0.40
   - `batch_classify_categories()` assigns to Programming/Data/Cloud/Web/Soft Skills
   - `_estimate_proficiency_enhanced()` checks a ±100-char window around each skill mention for keywords like "advanced", "5+ years", "built", returning a score 0.5–1.0 and label (Beginner/Intermediate/Expert)
3. **`_calculate_experience_robust()`** — Parses date ranges such as `Jan 2020 - Present`, merges overlaps, falls back to explicit `N years` mentions, then maps to seniority labels
4. **`_extract_achievements()`** — Regex for `N%`, `$N`, `NM users` patterns with context windows
5. **`_analyze_skill_diversity()`** — Classifies profile as Specialist / Generalist / Broad Explorer
6. **`_generate_profile_summary()`** — Produces a human-readable 3–5 sentence AI-style summary
7. **`_generate_recommendations()`** — Rule-based actionable tips (career growth, branding, experience)

**Output JSON Profile:**
```json
{
  "contact_info": { "email": "...", "phone": "...", "links": [...] },
  "skills_by_category": {
    "Data & AI": [{"skill": "PyTorch", "proficiency": 0.92, "proficiency_level": "Expert"}]
  },
  "total_skills": 38,
  "experience": { "total_years": 4, "seniority_level": "Mid-Level" },
  "career_level": "Mid-Level",
  "skill_diversity": { "profile_type": "Full-Stack / Generalist", ... },
  "achievements": [{ "metric": "40%", "context": "..." }],
  "strengths": ["Seasoned Professional with 4+ years..."],
  "profile_summary": "A Mid-Level professional...",
  "recommendations": [{ "priority": "High", "suggestion": "..." }]
}
```

---

### `core/job_scraper.py` — Live Market Intelligence
**Role:** Harvests real job listings from the open web without being blocked.

**Strategy — "Search Engine Dorking":**
Direct API access to job boards is blocked. Instead, DuckDuckGo is used to search within specific domain namespaces:
```
# Example dork query:
site:linkedin.com/jobs/view "Data Scientist" Malaysia
site:jobstreet.com.my "Machine Learning Engineer" Malaysia
site:malaysia.indeed.com "Python Developer" Malaysia
site:glassdoor.com "AI Engineer" Malaysia
```
- Gets top 6 results per keyword per platform
- Extracts title, URL, and the search snippet (which often contains key requirements)
- 2–4s random sleep between requests to avoid rate-limiting
- **Fallback:** If all platforms return 0 results, `generate_synthetic_jobs()` builds structured job dicts from `data/job_templates.py`

---

### `core/job_matcher.py` — Semantic Matchmaker
**Role:** Scores each candidate–job pair across three dimensions.

**Matching Algorithm:**

```
Step 1: Extract job requirements
  - Taxonomy and aliases identify known skills first
  - Regex finds additional capitalised tokens from job description
  - batch_filter_skills() validates unknown candidates (threshold ≥ 0.45)

Step 2: Skill Match Score
  For each required skill:
    → Try exact case-insensitive match first (fastest)
    → Fall back to find_best_match() semantic match (threshold 0.70)
  score = matched_count / required_count

Step 3: Experience Match Score
  - Extract "N+ years" from job description
  - Compare to candidate's total_years
  - Returns 1.0 (meets), 0.8 (1yr short), 0.5 (≤3yr short), 0.2 (major gap)

Step 4: Title Semantic Match
  - get_similarity(job_title, f"{career_level} Developer")

Step 5: Final Weighted Score
  overall = (skill_score × 0.60) + (title_sim × 0.20) + (exp_score × 0.20)
```

**Match Quality Labels:**

| Score | Label | Priority |
|---|---|---|
| ≥ 0.80 | Excellent | 🔥 URGENT |
| ≥ 0.65 | Strong | ✅ HIGH |
| ≥ 0.50 | Good | 📝 MEDIUM |
| < 0.50 | Weak | ⚠️ LOW |

---

### `core/gap_analyzer.py` — Skill Gap Engine
**Role:** Identifies and prioritises what the candidate is missing at market scale.

**4-Step Algorithm:**

```
Step 1: Aggregation
  - Collect all missing_required skills from every match result
  - Count raw frequency: {"MLflow": 8, "Airflow": 6, "Spark": 4}

Step 2: Semantic Clustering (threshold 0.85 — very strict)
  - Prevents "React" and "ReactJS" from being counted separately
  - Merges synonyms into canonical clusters

Step 3: Severity Scoring
  - Severity = frequency × domain_weight
  - Domain weights:
      Programming   → 1.5× multiplier
      Data & AI     → 1.4×
      Cloud & DevOps→ 1.3×
      Web & UI      → 1.2×
      Soft Skills   → 0.8× (important but not hard blockers)
  - Market Penetration = (frequency / total_jobs) × 100 %

Step 4: Threshold-Based Triage
  - Critical:  market_penetration > 40% OR severity_score ≥ 2.5
  - Medium:    frequency > 1
  - Low:       single occurrence ("nice-to-have")
```

**Output:**
```json
{
  "critical_gaps": ["MLflow", "Airflow"],
  "medium_priority_gaps": ["FastAPI", "Terraform"],
  "low_priority_gaps": ["Tableau"],
  "detailed_analysis": [
    {"skill": "MLflow", "frequency": 8, "market_penetration": 72.7, "severity_score": 11.2}
  ]
}
```

---

### `core/learning_roadmap.py` — AI Career Coach
**Role:** Generates a personalised learning curriculum using Transfer Learning strategies via Llama 3.3.

**Workflow:**
1. Extracts current skills and experience level from profile
2. Builds a focused prompt (max 6 target skills to stay within context window)
3. The **Transfer Learning Prompt** instructs Llama 3.3 to:
   - Reference overlapping concepts from the candidate's existing stack
   - Suggest projects combining old and new skills
   - Estimate realistic timelines based on skill proximity
4. AI responds in structured JSON; post-processing adds **deterministic** resource links (no hallucinated URLs):
   - Programming → LeetCode + GitHub
   - Data & AI → Kaggle + Papers With Code
   - Cloud & DevOps → AWS Workshops + Docker Hub
   - Web & UI → MDN Web Docs
5. Resources sorted by difficulty: Low → Medium → High

**Fallback (no API key):** Returns rule-based template roadmap without AI content.

---

### `core/interviewer.py` — Context-Aware AI Interviewer
**Role:** Powers the end-to-end mock interview conversation via Groq LLMs and TTS.

**Key capabilities:**
- **Difficulty system (4 levels):** Each level has its own `expectation`, `technical_depth`, `behavioral_depth`, and example questions hard-coded in `difficulty_configs`
- **Focus system (3 modes):** `behavioral` (80/20 split), `technical` (90/10), `balanced` (50/50); each with topic lists
- **AI Engineer knowledge base:** Built-in domain knowledge about ML fundamentals, LLMs/RAG, Computer Vision, MLOps, System Design — injected into every system prompt
- **Structured JSON output:** Llama 3.3 runs in `json_object` response mode, returning `question`, `sample_answer`, and `answer_score` (5 rubric dimensions, each 1–10)
- **Progressive questioning:** Rounds 1–2 warm up, 3–5 core testing, 6–8 deep-dives, 9+ edge cases
- **TTS Pipeline:**
  - Tries **EdgeTTS** (`en-US-AriaNeural`) first for neural voice quality
  - Falls back to **gTTS** if EdgeTTS fails
  - Validates audio file size (> 1KB) before returning path

**Rubric Dimensions (each scored 1–10):**

| Dimension | What it measures |
|---|---|
| `content_relevance` | Did they actually answer the question? |
| `technical_depth` | Depth of technical knowledge shown |
| `communication_clarity` | Clarity and structure of the answer |
| `star_method_usage` | STAR framework adherence (behavioral) / structured problem solving (technical) |
| `specific_examples` | Concrete examples with quantified metrics |

---

### `core/speech_analyzer.py` — Speech Analytics Engine
**Role:** Extracts quantitative metrics from transcribed interview answers. Pure Python — no external ML dependencies.

**Metrics Computed:**

| Metric | How | Ideal Range |
|---|---|---|
| **Words Per Minute** | `word_count / (duration_sec / 60)` | 130–170 WPM |
| **Filler Word Count** | Regex patterns: `\bum\b`, `\buh\b`, `\byou know\b`, etc. | < 3% of words |
| **Verbal Confidence** | `assertive_count - hedge_count` normalised per 100 words | Net positive |
| **STAR Detection** | Keyword patterns for Situation / Task / Action / Result | ≥ 2/4 components |
| **Vocabulary Diversity** | Type-token ratio: `unique_words / total_words` | ≥ 0.55 |
| **Avg Sentence Length** | `word_count / sentence_count` | 12–25 words |

**Component Scores (0–100) → Composite `overall_speech_score`:**
```
overall = WPM (20%) + Filler Control (25%) + Confidence (25%) + Structure (15%) + Vocabulary (15%)
```

---

### `core/interview_scorer.py` — Performance Scoring Engine
**Role:** Merges LLM answer quality, speech analytics, and camera data into a single quantitative performance score.

**Dimension Weights:**

| Dimension | With Camera | Without Camera |
|---|---|---|
| Content (LLM) | 35% | 45% |
| Speech Delivery | 25% | 30% |
| Body Language | 20% | — |
| Structure / STAR | 20% | 25% |

**Content Score breakdown:**
```
content_score = (content_relevance × 30%) + (technical_depth × 30%)
              + (communication_clarity × 25%) + (specific_examples × 15%)
```

**Letter Grade Scale:**

| Score | Grade | | Score | Grade |
|---|---|---|---|---|
| ≥ 93 | A | | 77–79 | C+ |
| 90–92 | A- | | 73–76 | C |
| 87–89 | B+ | | 70–72 | C- |
| 83–86 | B | | 67–69 | D+ |
| 80–82 | B- | | 60–66 | D/D- |
| | | | < 60 | F |

**Session Report** (`get_session_report()`): Averages all per-answer scores, identifies top strengths, improvement areas, detects improvement trajectory (scores improving in 2nd half vs 1st half), and summarises speech/camera aggregate stats.

---

### `core/camera_stream.py` + `core/camera_analyzer.py` — Vision Pipeline
**Role:** Real-time body language analysis during interview via webcam.

- Uses `streamlit-webrtc` for browser-based WebRTC video streaming
- `InterviewVideoProcessor` processes every 3rd frame (≈10 FPS analysis) to maintain performance
- `CameraAnalyzer` (MediaPipe) tracks:
  - **Eye contact %** — Iris landmark projection vs. screen midpoint
  - **Posture score** — Shoulder alignment, head tilt angle
  - **Movement stability** — Frame-to-frame landmark displacement
  - **Attention drift** — Head rotation away from screen
- Thread-safe `_lock` ensures main Streamlit thread can read latest analysis safely

---

### `core/resume_tailor.py` — ATS Optimisation Agent
**Role:** Rewrites the candidate's resume profile to maximise match with a target job description.

**Rules enforced in the system prompt:**
1. **Truthfulness** — Never invent experience; only optimise what exists
2. **ATS Keyword Injection** — Extract top 5 technical keywords from JD; ensure they appear in summary/skills
3. **STAR Method Rewrite** — Transform bullet points: `[Action Verb] + [Context] + [Result/Metric]`
4. **Skill Re-Ranking** — Move JD-relevant skills to the top of each category list
5. **Summary Hook** — 3-sentence elevator pitch strictly aligned with the target role

**Reliability safeguard:** If the LLM omits `contact_info` or restructures `experience` incorrectly, the original values are restored from the input profile before returning.

---

### `core/agent_graph.py` — Agentic Cover Letter (LangGraph)
**Role:** A two-node agentic workflow that researches a company before writing a personalised cover letter.

```
State: { company_name, job_title, job_description, resume_text, research_data, cover_letter }

Node 1 — Researcher:
  → DuckDuckGoSearchRun: "recent news mission values work culture of {company}"
  → Stores results in state["research_data"]

Node 2 — Writer:
  → ChatPromptTemplate: Uses resume_text + job_title + research_data
  → Instructions: Open with company news hook, connect candidate skills to JD
  → Writes to state["cover_letter"]

Edge: researcher → writer → END
```

---

### `core/pipeline.py` — Shared Analysis Orchestrator
**Role:** Runs the resume → jobs → matches → gaps → roadmap workflow once for both Streamlit and CLI entrypoints.

`CareerAnalysisPipeline.run_resume_market_analysis()` accepts a resume path, keywords, location, optional API key, and optional progress callback. It returns the parsed resume text, profile, scraped jobs, matches, gap analysis, roadmap, market snapshot/history, and dependency chain.

---

### `app.py` — Streamlit Frontend
**Role:** Provides the interactive dashboard and delegates the core workflow to `CareerAnalysisPipeline`.

**Analysis flow triggered by "🚀 Run Analysis" button:**
1. Save uploaded file to `runtime/temp_uploads/`
2. Call `CareerAnalysisPipeline.run_resume_market_analysis()` with Streamlit status updates
3. Store returned `resume_text`, `resume_profile`, `matches`, `roadmap`, market snapshot/history, and dependency chain in session state
4. Render charts, job matches, roadmap, cover letter, resume tailoring, and mock interview tabs

**5 Dashboard Tabs:**

| Tab | Content |
|---|---|
| 📊 Market Analysis | Skill radar chart + market keyword word cloud |
| 💼 Job Matches | Ranked match table + AI Resume Tailor with PDF export |
| 🎓 Learning Roadmap | Skill-by-skill curriculum with resources and timelines |
| ✍️ AI Cover Letter | Agentic letter generator (LangGraph) with download button |
| 🎤 Mock Interview | Full voice/camera interview simulator with scoring |

---

### `main.py` — CLI Entry Point
**Role:** Provides an alternative command-line pipeline for batch/server-side processing (no browser required).

Runs the same shared `CareerAnalysisPipeline` headlessly, then writes timestamped reports to `output/`:
- Strategic job match CSV
- High-priority hotlist CSV
- Learning roadmap CSV
- Full analysis JSON
- `COVER_LETTER_1_<Company>.txt` for top viable matches
- `visual_skill_radar.png`
- `visual_market_wordcloud.png`

---

##  Configuration

### `.env` — Secrets
```bash
GROQ_API_KEY=gsk_...       # Required for all LLM features
```

### `config.py` — Global Settings
```python
# ── Job Search ────────────────────────────────────────
JOB_SEARCH_KEYWORDS = ["Data Scientist", "ML Engineer", "AI Engineer"]
JOB_SEARCH_LOCATION = "Malaysia"
TOTAL_MAX_JOBS = 30
INCLUDE_SYNTHETIC_JOBS = True       # Fallback if scraping returns 0 results

# ── Matching Weights ──────────────────────────────────
MATCHING_WEIGHTS = {
    'skills': 0.60,
    'title': 0.20,
    'experience': 0.20
}

SKILL_CATEGORY_WEIGHTS = {
    'ml_ai': 1.2,           # High-value AI skills
    'data_engineering': 1.1,
    'cloud': 1.1,
    'languages': 1.0,
    'databases': 1.0,
    'web_frameworks': 0.9,
    'tools': 0.8
}

# ── Runtime Paths ────────────────────────────────────
TEMP_UPLOADS_DIR = RUNTIME_DIR / "temp_uploads"
AUDIO_DIR = RUNTIME_DIR / "audio"

# ── Match Quality Thresholds ──────────────────────────
MATCH_THRESHOLDS = {
    'excellent': 0.85,
    'strong': 0.70,
    'good': 0.55,
    'fair': 0.40
}

# ── Interview Model Settings ──────────────────────────
# Configured directly in core/interviewer.py:
LLM_MODEL    = "llama-3.3-70b-versatile"   # Groq model
STT_MODEL    = "whisper-large-v3-turbo"     # Whisper model
TTS_VOICE    = "en-US-AriaNeural"           # EdgeTTS voice
```

---
