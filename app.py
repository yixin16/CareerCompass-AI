"""
CareerCompass AI - Web Interface
A Streamlit-based dashboard for the Resume Analyzer system.
"""

import os
import re
import uuid
from dotenv import load_dotenv

load_dotenv()
# 1. Suppress TensorFlow/Keras Warnings immediately
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['USE_TF'] = '0'  # The embedding stack uses PyTorch; avoid importing TensorFlow/Keras.
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'
server_groq_key = os.getenv("GROQ_API_KEY", "")

import streamlit as st
import pandas as pd
import time
from pathlib import Path
import shutil
import json
from html import escape
from datetime import datetime
from utils.session_runtime import SessionRuntimePaths
from utils.audio import read_audio_bytes, wav_duration_seconds

# --- IMPORT CORE MODULES ---
# Wrap imports in try/except to prevent crash if run from wrong directory
try:
    from core.resume_parser import ResumeParser
    from core.resume_analyzer import UltraIntelligentResumeAnalyzer
    from core.job_scraper import MultiSourceJobScraper
    from core.job_matcher import IntelligentJobMatcher
    from core.gap_analyzer import SkillGapAnalyzer
    from core.learning_roadmap import LearningRoadmapGenerator
    from core.cover_letter_generator import CoverLetterGenerator
    from core.resume_tailor import tailor_resume
    from core.agent_graph import init_agent_graph 
    from core.interviewer import MockInterviewer
    from core.speech_analyzer import SpeechAnalyzer
    from core.interview_scorer import InterviewScorer
    from core.market_intelligence import MarketIntelligenceEngine
    from core.skill_graph import SkillDependencyResolver
    from core.resume_optimizer import ResumeVersionOptimizer
    from core.pipeline import CareerAnalysisPipeline
    from utils.visualizer import ReportVisualizer
    from utils.pdf_generator import create_resume_pdf
    from utils.market_charts import (
        plot_skill_demand_bar, plot_skill_frequency_treemap,
        plot_trend_lines, plot_technology_growth, plot_salary_distribution,
    )
except ImportError as e:
    st.error(f"Error importing core modules: {e}")
    st.stop()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="CareerCompass AI",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource(show_spinner=False)
def load_camera_runtime():
    """Load optional camera dependencies only after the user enables the feature."""
    try:
        from streamlit_webrtc import webrtc_streamer, WebRtcMode
        from core.camera_stream import (
            InterviewVideoProcessor,
            camera_support_reason,
            is_camera_supported,
        )
        available = is_camera_supported()
        return {
            'available': available,
            'reason': camera_support_reason() if not available else '',
            'streamer': webrtc_streamer,
            'mode': WebRtcMode,
            'processor': InterviewVideoProcessor,
        }
    except ImportError:
        return {
            'available': False,
            'reason': 'Camera analysis dependencies are not installed.',
            'streamer': None,
            'mode': None,
            'processor': None,
        }

# --- SESSION STATE INITIALIZATION ---
if 'analysis_complete' not in st.session_state:
    st.session_state['analysis_complete'] = False
if 'resume_profile' not in st.session_state:
    st.session_state['resume_profile'] = None

if not server_groq_key:
    try:
        server_groq_key = st.secrets.get("GROQ_API_KEY", "")
    except FileNotFoundError:
        server_groq_key = ""
    
# NEW: Add these for the Mock Interviewer
if 'interview_history' not in st.session_state:
    st.session_state['interview_history'] = []

if 'last_audio' not in st.session_state:
    st.session_state['last_audio'] = None

# --- CUSTOM CSS STYLING ---
st.markdown("""
    <style>
    :root {
        color-scheme: light dark;
        --cc-primary: #7067e8;
        --cc-primary-strong: #574fd1;
        --cc-accent: #1f9d73;
        --cc-warm: #d99018;
        --cc-radius-sm: 10px;
        --cc-radius: 14px;
        --cc-radius-lg: 22px;
        --cc-line: color-mix(in srgb, CanvasText 12%, transparent);
        --cc-line-strong: color-mix(in srgb, CanvasText 19%, transparent);
        --cc-surface: color-mix(in srgb, Canvas 95%, CanvasText 5%);
        --cc-surface-soft: color-mix(in srgb, Canvas 97%, CanvasText 3%);
        --cc-shadow: 0 16px 44px rgba(15, 23, 42, 0.08);
        --cc-shadow-soft: 0 8px 24px rgba(15, 23, 42, 0.055);
    }
    html { scroll-behavior: smooth; }
    body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
        font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    ::selection { background: color-mix(in srgb, var(--cc-primary) 28%, transparent); }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 88% -8%, rgba(112, 103, 232, 0.11), transparent 30rem),
            radial-gradient(circle at 3% 48%, rgba(31, 157, 115, 0.055), transparent 24rem),
            Canvas;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppDeployButton"] { display: none; }
    .block-container {
        max-width: 1280px;
        padding: 2rem 2rem 6rem;
    }
    .block-container > [data-testid="stVerticalBlock"] {
        gap: 1.15rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid var(--cc-line);
        background: Canvas;
    }
    [data-testid="stSidebarUserContent"] {
        padding-top: 1.25rem;
    }
    .cc-brand {
        padding: 0.25rem 0 0.65rem;
    }
    .cc-brand-head {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .cc-brand-mark {
        display: inline-flex;
        width: 2.45rem;
        height: 2.45rem;
        align-items: center;
        justify-content: center;
        flex: 0 0 auto;
        border-radius: 12px;
        color: white;
        font-size: 1.15rem;
        background: linear-gradient(145deg, var(--cc-primary), #8d66d9);
        box-shadow: 0 9px 24px rgba(87, 79, 209, 0.24);
    }
    .cc-brand h2 { margin: 0; font-size: 1.16rem; letter-spacing: -0.02em; }
    .cc-brand p { margin: 0.7rem 0 0; opacity: 0.62; font-size: 0.82rem; line-height: 1.5; }
    .cc-sidebar-note {
        margin: 0.9rem 0 0;
        padding: 0.75rem 0.85rem;
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius-sm);
        color: color-mix(in srgb, CanvasText 68%, transparent);
        font-size: 0.76rem;
        line-height: 1.45;
        background: color-mix(in srgb, Canvas 86%, transparent);
    }
    .cc-hero {
        position: relative;
        overflow: hidden;
        padding: clamp(1.75rem, 4vw, 3.2rem);
        margin-bottom: 1.1rem;
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius-lg);
        background:
            linear-gradient(135deg, color-mix(in srgb, var(--cc-primary) 9%, var(--cc-surface)), var(--cc-surface));
        box-shadow: var(--cc-shadow);
        animation: cc-rise 420ms cubic-bezier(.2,.8,.2,1) both;
    }
    .cc-hero::after {
        content: "";
        position: absolute;
        width: 17rem;
        height: 17rem;
        right: -8rem;
        top: -9rem;
        border-radius: 999px;
        background: color-mix(in srgb, var(--cc-primary) 15%, transparent);
        filter: blur(2px);
        pointer-events: none;
    }
    .cc-hero > * { position: relative; z-index: 1; }
    .cc-hero-compact { padding-top: 2rem; padding-bottom: 2rem; }
    .cc-trust-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1.25rem;
    }
    .cc-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.38rem 0.66rem;
        border: 1px solid var(--cc-line);
        border-radius: 999px;
        color: color-mix(in srgb, CanvasText 72%, transparent);
        background: color-mix(in srgb, Canvas 76%, transparent);
        font-size: 0.75rem;
        font-weight: 650;
    }
    .cc-chip-dot {
        width: 0.38rem;
        height: 0.38rem;
        border-radius: 50%;
        background: var(--cc-accent);
    }
    .cc-jump-nav {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0 0 1.2rem;
        color: color-mix(in srgb, CanvasText 54%, transparent);
        font-size: 0.76rem;
    }
    .cc-jump-nav > span { margin-right: 0.15rem; font-weight: 650; }
    .cc-jump-nav a {
        padding: 0.38rem 0.65rem;
        border: 1px solid var(--cc-line);
        border-radius: 999px;
        color: color-mix(in srgb, CanvasText 75%, transparent) !important;
        background: var(--cc-surface-soft);
        text-decoration: none !important;
        font-weight: 650;
        transition: border-color 140ms ease, color 140ms ease, transform 140ms ease;
    }
    .cc-jump-nav a:hover {
        transform: translateY(-1px);
        border-color: color-mix(in srgb, var(--cc-primary) 50%, var(--cc-line));
        color: CanvasText !important;
    }
    .cc-kicker {
        color: var(--cc-primary);
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .cc-hero h1 {
        max-width: 880px;
        margin: 0.55rem 0 0.7rem;
        font-size: clamp(2rem, 4vw, 3.25rem);
        line-height: 1.07;
        letter-spacing: -0.045em;
    }
    .cc-hero p { margin: 0; max-width: 790px; font-size: 1rem; opacity: 0.7; line-height: 1.68; }
    .cc-feature-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.8rem;
        margin: 0.8rem 0 1.5rem;
    }
    .cc-feature-card {
        min-height: 132px;
        padding: 1rem 1.05rem;
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius);
        background: var(--cc-surface-soft);
        box-shadow: var(--cc-shadow-soft);
        animation: cc-rise 420ms cubic-bezier(.2,.8,.2,1) both;
    }
    .cc-feature-card:nth-child(2) { animation-delay: 65ms; }
    .cc-feature-card:nth-child(3) { animation-delay: 130ms; }
    .cc-feature-index {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 1.7rem;
        height: 1.7rem;
        margin-bottom: 0.7rem;
        border-radius: 50%;
        color: var(--cc-primary);
        background: color-mix(in srgb, var(--cc-primary) 13%, transparent);
        font-size: 0.72rem;
        font-weight: 800;
    }
    .cc-feature-card h3 { margin: 0 0 0.35rem; font-size: 0.94rem; }
    .cc-feature-card p { margin: 0; opacity: 0.63; font-size: 0.82rem; line-height: 1.5; }
    .cc-section-note {
        margin: -0.25rem 0 1rem;
        opacity: 0.62;
        font-size: 0.88rem;
        line-height: 1.55;
    }
    .cc-section-intro {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 1rem;
        margin: 1.35rem 0 0.8rem;
    }
    .cc-section-intro h2 { margin: 0; font-size: 1.45rem; letter-spacing: -0.025em; }
    .cc-section-intro p { margin: 0.3rem 0 0; max-width: 720px; opacity: 0.62; font-size: 0.86rem; }
    .cc-insight-card {
        padding: 1rem 1.1rem;
        border-left: 3px solid var(--cc-primary);
        border-radius: 0 var(--cc-radius-sm) var(--cc-radius-sm) 0;
        background: color-mix(in srgb, var(--cc-primary) 6%, var(--cc-surface-soft));
        color: color-mix(in srgb, CanvasText 78%, transparent);
        line-height: 1.65;
    }
    .cc-match-heading {
        margin: 0;
        font-size: 1.08rem;
        line-height: 1.35;
        letter-spacing: -0.018em;
    }
    .cc-match-company {
        margin: 0.3rem 0 0;
        color: color-mix(in srgb, CanvasText 76%, transparent);
        font-weight: 700;
    }
    .cc-match-meta {
        margin: 0.32rem 0 0;
        color: color-mix(in srgb, CanvasText 56%, transparent);
        font-size: 0.78rem;
        line-height: 1.55;
    }
    .cc-match-note {
        display: inline-flex;
        margin-top: 0.7rem;
        padding: 0.26rem 0.5rem;
        border: 1px solid var(--cc-line);
        border-radius: 999px;
        color: color-mix(in srgb, CanvasText 62%, transparent);
        background: var(--cc-surface-soft);
        font-size: 0.7rem;
        font-weight: 650;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--cc-line) !important;
        border-radius: var(--cc-radius) !important;
        background: color-mix(in srgb, var(--cc-surface-soft) 86%, transparent);
        box-shadow: var(--cc-shadow-soft);
    }
    h1, h2, h3 { letter-spacing: -0.025em; }
    h2 { margin-top: 1.65rem; }
    [data-testid="stForm"] {
        padding: 1rem;
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius);
        background: var(--cc-surface-soft);
    }
    div[data-testid="stMetric"] {
        min-height: 112px;
        padding: 1.05rem 1.1rem;
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius);
        background: var(--cc-surface-soft);
        box-shadow: var(--cc-shadow-soft);
        transition: border-color 160ms ease, transform 160ms ease, background 160ms ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: color-mix(in srgb, var(--cc-primary) 42%, var(--cc-line));
        background: color-mix(in srgb, var(--cc-primary) 5%, var(--cc-surface-soft));
    }
    div[data-testid="stMetric"] label {
        opacity: 0.58;
        font-size: 0.76rem;
        letter-spacing: 0.025em;
    }
    div[data-testid="stMetricValue"] { letter-spacing: -0.035em; }
    [data-testid="stExpander"] {
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius);
        overflow: hidden;
        background: color-mix(in srgb, var(--cc-surface-soft) 82%, transparent);
        transition: border-color 160ms ease, background 160ms ease;
    }
    [data-testid="stExpander"]:hover { border-color: var(--cc-line-strong); }
    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed color-mix(in srgb, var(--cc-primary) 42%, var(--cc-line));
        border-radius: var(--cc-radius);
        background: color-mix(in srgb, var(--cc-primary) 4%, transparent);
    }
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div,
    [data-baseweb="select"] > div {
        border-color: var(--cc-line) !important;
        border-radius: var(--cc-radius-sm) !important;
        background: color-mix(in srgb, Canvas 88%, transparent) !important;
        transition: border-color 140ms ease, box-shadow 140ms ease;
    }
    [data-baseweb="input"] > div:focus-within,
    [data-baseweb="textarea"] > div:focus-within,
    [data-baseweb="select"] > div:focus-within {
        border-color: color-mix(in srgb, var(--cc-primary) 70%, var(--cc-line)) !important;
        box-shadow: 0 0 0 3px color-mix(in srgb, var(--cc-primary) 15%, transparent) !important;
    }
    .stButton > button, .stDownloadButton > button {
        width: 100%; 
        min-height: 2.8rem;
        border-radius: var(--cc-radius-sm);
        font-weight: 700;
        transition: transform 140ms ease, box-shadow 140ms ease, border-color 140ms ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        border-color: color-mix(in srgb, var(--cc-primary) 55%, var(--cc-line));
        box-shadow: 0 8px 22px rgba(87, 79, 209, 0.15);
    }
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
        outline: 3px solid color-mix(in srgb, var(--cc-primary) 28%, transparent);
        outline-offset: 2px;
    }
    [data-testid="stBaseButton-primary"] {
        border: 0;
        background: linear-gradient(135deg, var(--cc-primary-strong), var(--cc-primary));
        box-shadow: 0 9px 24px rgba(87, 79, 209, 0.18);
    }
    [data-baseweb="tab-list"] {
        position: sticky;
        top: 0.65rem;
        z-index: 20;
        gap: 0.2rem;
        overflow-x: auto;
        padding: 0.45rem;
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius);
        background: color-mix(in srgb, Canvas 88%, transparent);
        box-shadow: 0 8px 26px rgba(15, 23, 42, 0.07);
        backdrop-filter: blur(14px);
    }
    [data-baseweb="tab"] {
        flex: 0 0 auto;
        border-radius: 9px;
        min-height: 2.65rem;
        padding-left: 1rem;
        padding-right: 1rem;
        color: color-mix(in srgb, CanvasText 62%, transparent);
        font-size: 0.83rem;
        font-weight: 650;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        color: CanvasText;
        background: color-mix(in srgb, var(--cc-primary) 12%, transparent);
    }
    [data-testid="stAlert"] {
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius);
        box-shadow: none;
    }
    [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
        overflow: hidden;
        border: 1px solid var(--cc-line);
        border-radius: var(--cc-radius);
    }
    [data-testid="stProgress"] > div > div { border-radius: 999px; }
    [data-testid="stProgress"] > div > div > div {
        background: linear-gradient(90deg, var(--cc-primary-strong), var(--cc-primary));
    }
    hr { margin: 1.65rem 0; opacity: 0.25; }
    @keyframes cc-rise {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (max-width: 900px) {
        .cc-feature-grid { grid-template-columns: 1fr; }
        .cc-feature-card { min-height: auto; }
        .block-container { padding-left: 1.2rem; padding-right: 1.2rem; }
    }
    @media (max-width: 700px) {
        [data-testid="stSidebar"] {
            background: Canvas !important;
            box-shadow: 18px 0 45px rgba(0, 0, 0, 0.28);
        }
        .block-container { padding: 0.9rem 0.85rem 4rem; }
        .cc-hero { padding: 1.4rem; border-radius: 18px; }
        .cc-hero h1 { font-size: 2rem; }
        .cc-trust-row { gap: 0.35rem; }
        .cc-chip { font-size: 0.7rem; }
        .cc-jump-nav > span { width: 100%; }
        .cc-section-intro { display: block; }
        div[data-testid="stMetric"] { min-height: 92px; }
        [data-baseweb="tab-list"] { top: 0.35rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        html { scroll-behavior: auto; }
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
""", unsafe_allow_html=True)


# --- HELPER FUNCTIONS ---

def safe_json_parse(data):
    """
    Fixes 'AttributeError: str object has no attribute get'.
    Ensures the input is a Dictionary, even if the AI returned a JSON string.
    """
    if isinstance(data, dict):
        return data
    
    if isinstance(data, str):
        try:
            # Try to clean code blocks if LLM wrapped them in ```json ... ```
            clean_str = data.strip()
            if clean_str.startswith("```json"):
                clean_str = clean_str.split("```json")[1].split("```")[0]
            elif clean_str.startswith("```"):
                clean_str = clean_str.split("```")[1].split("```")[0]
            
            return json.loads(clean_str)
        except json.JSONDecodeError:
            st.warning("Warning: AI response was not valid JSON. Using partial data.")
            return {}
    
    return {}


JOB_QUALITY = {
    'verified_job_page': {
        'label': 'Verified full posting',
        'badge': '● Verified',
        'confidence': 'High confidence',
        'explanation': 'The full job page and structured JobPosting data were retrieved.',
    },
    'search_snippet_partial': {
        'label': 'Partial search snippet',
        'badge': '◐ Partial',
        'confidence': 'Limited confidence',
        'explanation': 'The job page blocked or failed retrieval. Matching uses the search snippet and is capped at 60%.',
    },
    'synthetic_demo': {
        'label': 'Demo data',
        'badge': '○ Demo',
        'confidence': 'Not market evidence',
        'explanation': 'A synthetic example is shown only when no usable live result is available.',
    },
}

COMPANY_IDENTITY = {
    'schema_org': {
        'label': 'Verified on the job page',
        'short': 'Page verified',
    },
    'job_board_listing': {
        'label': 'Published on the job-board listing card',
        'short': 'Listing verified',
    },
    'page_visible_metadata': {
        'label': 'Recovered from visible job-page metadata',
        'short': 'Page metadata',
    },
    'search_result_title': {
        'label': 'Recovered from the search-result title',
        'short': 'Search title',
    },
    'search_snippet': {
        'label': 'Recovered from the search snippet',
        'short': 'Search snippet',
    },
    'url_slug': {
        'label': 'Inferred from the public job URL',
        'short': 'URL inferred',
    },
    'legacy_candidate': {
        'label': 'Supplied by the discovery result',
        'short': 'Discovery result',
    },
    'synthetic': {
        'label': 'Synthetic demo employer',
        'short': 'Demo',
    },
    'not_disclosed': {
        'label': 'The employer was not disclosed in accessible evidence',
        'short': 'Not disclosed',
    },
}


def job_quality_details(match):
    """Return readable listing provenance for tables, filters, and detail panels."""
    quality = match.get('data_quality', 'unknown')
    return JOB_QUALITY.get(quality, {
        'label': 'Unknown source quality',
        'badge': '? Unknown',
        'confidence': 'Unknown confidence',
        'explanation': 'No provenance metadata was supplied for this result.',
    })


def company_identity_details(match):
    """Explain where an employer name came from without overstating certainty."""
    company_value = str(match.get('company') or '').strip().lower()
    source = match.get('company_source') or (
        'legacy_candidate'
        if company_value not in {
            '', 'unknown', 'unknown company', 'n/a', 'employer not disclosed',
        }
        else 'not_disclosed'
    )
    details = COMPANY_IDENTITY.get(source, COMPANY_IDENTITY['not_disclosed'])
    confidence = float(
        match.get(
            'company_confidence',
            0.5 if source == 'legacy_candidate' else 0.0,
        )
        or 0.0
    )
    return {
        **details,
        'source': source,
        'confidence': confidence,
        'confidence_percent': round(confidence * 100),
        'is_inferred': bool(match.get('company_inferred', False)),
    }


def readable_partial_reason(reason):
    if not reason:
        return ''
    reason_map = {
        'http_403': 'The job board refused automated page access (HTTP 403).',
        'http_429': 'The job board rate-limited page access (HTTP 429).',
        'request_failed_after_retry': 'The page remained unreachable after one retry.',
        'missing_schema_org_job_posting': 'The page did not expose a complete structured job posting.',
        'incomplete_job_page': 'The retrieved page did not contain a complete job description.',
    }
    if reason.startswith('domain_circuit_open_after_http_'):
        return 'Further requests to this blocked job-board domain were skipped for this run.'
    if reason.startswith('http_5'):
        return 'The job board had a server error after one retry.'
    return reason_map.get(reason, reason.replace('_', ' ').capitalize() + '.')


def format_experience_duration(years):
    years = float(years or 0)
    if years < 1:
        months = max(1, round(years * 12))
        return f"{months} month{'s' if months != 1 else ''}"
    return f"{years:g} year{'s' if years != 1 else ''}"


def clean_editor_text(value):
    """Normalize empty data-editor cells without turning NaN into profile evidence."""
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return ''
    return str(value).strip()

def save_uploaded_file(uploadedfile, uploads_dir: Path):
    """Helper to save uploaded file to disk so parser can read it."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_suffix = Path(uploadedfile.name).suffix.lower()
    file_path = uploads_dir / f"{uuid.uuid4().hex}{safe_suffix}"
    with open(file_path, "wb") as f:
        f.write(uploadedfile.getbuffer())
    return file_path


def rebuild_skills_from_user_input(analyzer, skills_text, previous_skills):
    """Rebuild categorized skills while retaining existing evidence where possible."""
    requested = list(dict.fromkeys(
        skill.strip() for skill in skills_text.split(',') if skill.strip()
    ))
    previous_by_name = {
        item.get('skill', '').lower(): item
        for category in previous_skills.values()
        for item in category if isinstance(item, dict)
    }
    categorized = analyzer.ai.batch_classify_categories(requested)
    rebuilt = {}
    for category, skill_names in categorized.items():
        rebuilt[category] = []
        for skill_name in skill_names:
            existing = previous_by_name.get(skill_name.lower(), {})
            evidence = list(existing.get('evidence', []))
            evidence.append({
                'type': 'user_verified',
                'confidence': 1.0,
            })
            rebuilt[category].append({
                **existing,
                'skill': skill_name,
                'proficiency': existing.get('proficiency', 0.65),
                'proficiency_level': existing.get('proficiency_level', 'Intermediate'),
                'evidence': evidence,
                'evidence_count': len(evidence),
                'evidence_confidence': 1.0,
                'verification_status': 'user_verified',
            })
    return rebuilt


def recompute_profile_dependent_outputs(profile, jobs, api_key=None):
    """Refresh matches, gaps, roadmap, and dependency graph after profile edits."""
    matcher = IntelligentJobMatcher()
    matches = [matcher.match_with_intelligent_insights(profile, job) for job in jobs]
    quality_rank = {
        'verified_job_page': 2,
        'search_snippet_partial': 1,
        'synthetic_demo': 0,
    }
    matches.sort(
        key=lambda item: (
            quality_rank.get(item.get('data_quality'), 0),
            item.get('overall_score', 0),
        ),
        reverse=True,
    )
    gaps = SkillGapAnalyzer().analyze_gaps(profile, matches)
    skills_to_learn = (
        gaps.get('critical_gaps', [])[:5]
        + gaps.get('medium_priority_gaps', [])[:3]
    )
    roadmap = LearningRoadmapGenerator(api_key=api_key).create_personalized_roadmap(
        missing_skills=skills_to_learn,
        resume_profile=profile,
    )
    severity = {
        item.get('skill', ''): item.get('severity_score', 0)
        for item in gaps.get('detailed_analysis', [])
    }
    dependency_chain = SkillDependencyResolver().build_dependency_chain(
        missing_skills=skills_to_learn,
        known_skills=CareerAnalysisPipeline._flatten_profile_skills(profile),
        gap_severity=severity,
    )
    return matches, gaps, roadmap, dependency_chain

# --- SESSION STATE INITIALIZATION ---
if 'analysis_complete' not in st.session_state:
    st.session_state['analysis_complete'] = False
if 'resume_profile' not in st.session_state:
    st.session_state['resume_profile'] = None
if 'resume_text' not in st.session_state:
    st.session_state['resume_text'] = ""
if 'matches' not in st.session_state:
    st.session_state['matches'] = None
if 'roadmap' not in st.session_state:
    st.session_state['roadmap'] = None
if 'runtime_session_id' not in st.session_state:
    st.session_state['runtime_session_id'] = uuid.uuid4().hex

session_paths = SessionRuntimePaths.create(st.session_state['runtime_session_id'])


# --- SIDEBAR ---
with st.sidebar:
    st.markdown("""
        <div class="cc-brand">
            <div class="cc-brand-head">
                <div class="cc-brand-mark">🧭</div>
                <h2>CareerCompass AI</h2>
            </div>
            <p>A private workspace for evidence-backed career decisions.</p>
        </div>
    """, unsafe_allow_html=True)
    st.divider()

    # 1. API Configuration
    with st.expander("AI writing settings", expanded=False):
        groq_key = st.text_input(
            "Groq API Key", 
            value="",
            type="password", 
            help="Optional per-session override. Server-side keys are never sent to the browser."
        )

        if groq_key:
            st.caption("✅ Using a key supplied only for this browser session")
        elif server_groq_key:
            st.caption("✅ Server-side AI is configured; the key remains hidden")
        else:
            st.info("AI writing and interview features require a Groq key; local analysis still works.")

    # 2. Resume Upload
    st.subheader("1. Add your resume")
    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=['pdf', 'docx', 'txt'],
        help="PDF, DOCX, or TXT. Files remain inside this browser session's local runtime folder.",
    )
    
    # 3. Search Parameters
    st.subheader("2. Set your target")
    default_keywords = "Data Scientist, Machine Learning Engineer"
    keywords_input = st.text_area(
        "Target roles",
        value=default_keywords,
        help="Separate multiple job titles with commas.",
        height=92,
    )
    location_input = st.text_input(
        "Search location",
        value="Malaysia",
        help="Market salary currency follows this location (for example, Malaysia uses MYR).",
    )
    
    st.divider()
    run_btn = st.button(
        "Analyze resume and market",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
        help="Upload a resume to begin." if uploaded_file is None else "Build your profile and scan the selected market.",
    )

    st.markdown(
        '<div class="cc-sidebar-note">Resume files and generated artifacts stay inside this local, session-isolated workspace.</div>',
        unsafe_allow_html=True,
    )
    
    if st.session_state['analysis_complete']:
        st.success("Workspace ready")

# --- MAIN LOGIC ---

# Header
if not st.session_state['analysis_complete']:
    st.markdown("""
        <section class="cc-hero">
            <div class="cc-kicker">Career intelligence, grounded in evidence</div>
            <h1>Make your next career move with clarity.</h1>
            <p>Transform your resume into a verified professional profile, compare it with live
            opportunities, and turn the most important gaps into a practical plan.</p>
            <div class="cc-trust-row">
                <span class="cc-chip"><span class="cc-chip-dot"></span> Local-first</span>
                <span class="cc-chip"><span class="cc-chip-dot"></span> Evidence-backed</span>
                <span class="cc-chip"><span class="cc-chip-dot"></span> Human-verifiable</span>
            </div>
        </section>
        <section class="cc-feature-grid" aria-label="CareerCompass workflow">
            <article class="cc-feature-card">
                <span class="cc-feature-index">01</span>
                <h3>Understand your profile</h3>
                <p>Review your employment timeline, professional evidence, technical depth, and role readiness.</p>
            </article>
            <article class="cc-feature-card">
                <span class="cc-feature-index">02</span>
                <h3>Read the market clearly</h3>
                <p>Compare job fit while keeping verified pages, partial snippets, and demo data distinct.</p>
            </article>
            <article class="cc-feature-card">
                <span class="cc-feature-index">03</span>
                <h3>Act on what matters</h3>
                <p>Prioritize gaps, build a learning path, tailor documents, and practise interviews.</p>
            </article>
        </section>
    """, unsafe_allow_html=True)

active_api_key = groq_key.strip() or server_groq_key

if run_btn:
    if not uploaded_file:
        st.error("Please upload a resume first.")
    else:
        # Clear previous results
        st.session_state['analysis_complete'] = False
        
        # --- PROCESSING STATUS ---
        with st.status("🚀 Starting Career Analysis...", expanded=True) as status:
            file_path = save_uploaded_file(uploaded_file, session_paths.uploads)
            keywords = [k.strip() for k in keywords_input.split(',') if k.strip()]

            pipeline = CareerAnalysisPipeline(
                output_dir=session_paths.output,
                resume_versions_path=session_paths.resume_versions,
                market_snapshots_dir=session_paths.market_snapshots,
            )
            result = pipeline.run_resume_market_analysis(
                resume_path=file_path,
                keywords=keywords,
                location=location_input,
                max_jobs=10,
                api_key=active_api_key or None,
                progress=status.write,
            )

            st.session_state['resume_text'] = result['resume_text']
            st.session_state['resume_profile'] = safe_json_parse(result['profile'])
            st.session_state['current_version_id'] = result['current_version']['version_id']
            st.session_state['scraped_jobs'] = result['jobs']
            st.session_state['matches'] = result['matches']
            st.session_state['roadmap'] = result['roadmap']
            st.session_state['market_snapshot'] = result['market_snapshot']
            st.session_state['market_history'] = result['market_history']
            st.session_state['dependency_chain'] = result['dependency_chain']
            st.session_state['data_provenance'] = result['data_provenance']

            status.write(f"✓ Found {len(result['jobs'])} relevant positions")

            if len(result['jobs']) > 0:
                status.update(label="✅ Analysis Complete!", state="complete", expanded=False)
                st.session_state['analysis_complete'] = True
                # Start the dashboard on a clean render instead of leaving the
                # pre-analysis landing content above the completed workspace.
                st.rerun()
            else:
                status.update(label="❌ No jobs found. Try different keywords.", state="error")
                st.error("No jobs found for these keywords. Please try broader terms.")

# --- DASHBOARD DISPLAY ---

if st.session_state['analysis_complete']:
    profile = st.session_state['resume_profile']
    matches = st.session_state['matches']
    roadmap = st.session_state['roadmap']
    data_provenance = st.session_state.get('data_provenance', {})

    candidate_name = escape(str(profile.get('contact_info', {}).get('name') or 'Candidate'))
    profile_status = (
        "Profile verified" if profile.get('verification_status') == 'user_verified'
        else "Ready for review"
    )
    verified_jobs = int(data_provenance.get('verified_jobs', 0) or 0)
    partial_jobs = int(data_provenance.get('partial_jobs', 0) or 0)
    st.markdown(f"""
        <section class="cc-hero cc-hero-compact">
            <div class="cc-kicker">Your career workspace</div>
            <h1>{candidate_name}</h1>
            <p>Review the evidence behind your profile, then move through matches, market signals,
            skill priorities, and application preparation.</p>
            <div class="cc-trust-row">
                <span class="cc-chip"><span class="cc-chip-dot"></span> {profile_status}</span>
                <span class="cc-chip">{verified_jobs} verified job page{'s' if verified_jobs != 1 else ''}</span>
                <span class="cc-chip">{partial_jobs} provisional snippet{'s' if partial_jobs != 1 else ''}</span>
            </div>
        </section>
        <nav class="cc-jump-nav" aria-label="Dashboard sections">
            <span>Jump to</span>
            <a href="#profile-overview">Profile overview</a>
            <a href="#career-tools">Career tools</a>
        </nav>
    """, unsafe_allow_html=True)

    if data_provenance.get('synthetic_jobs', 0):
        st.warning(
            "⚠️ No verified job pages were available. Current matches use clearly labelled "
            "synthetic demo data and are excluded from market intelligence and trend history."
        )
    elif data_provenance.get('partial_jobs', 0):
        st.warning(
            "⚠️ Some job pages blocked direct access. Those roles use search snippets, are "
            "labelled Partial snippet, have scores capped at 60%, and are excluded from market trends."
        )
    
    st.markdown('<div id="profile-overview"></div>', unsafe_allow_html=True)
    st.header("Professional profile", divider="violet")
    st.markdown(
        '<p class="cc-section-note">Working years remain a factual employment-timeline metric. The displayed professional level also uses verified role responsibilities, technologies used at work, and demonstrated impact.</p>',
        unsafe_allow_html=True,
    )

    experience_info = profile.get('experience', {}) if isinstance(profile.get('experience', {}), dict) else {}
    maturity = experience_info.get('professional_maturity', {})
    components = maturity.get('components', {})
    technical_depth = maturity.get('technical_depth', {})
    years = float(experience_info.get('total_years', 0) or 0)
    evidence_col1, evidence_col2 = st.columns(2)
    evidence_col1.metric("Total working years", f"{years:g}")
    evidence_col2.metric(
        "Timeline level",
        experience_info.get(
            'timeline_seniority_level',
            experience_info.get('seniority_level', 'N/A'),
        ),
    )
    evidence_col3, evidence_col4 = st.columns(2)
    evidence_col3.metric(
        "Hybrid career level",
        profile.get('career_level', maturity.get('level', 'N/A')),
        delta=f"{maturity.get('overall_score', 0):g}/100 maturity",
        delta_color="off",
    )
    evidence_col4.metric(
        "Technical depth",
        f"{components.get('technical_depth', 0):g}/100",
        delta=technical_depth.get('label', 'Evidence not yet calculated'),
        delta_color="off",
    )

    if components:
        with st.expander("Professional maturity evidence", expanded=False):
            st.caption("Deterministic weighting: timeline 45% · role scope 25% · work-evidenced technology 20% · impact 10%")
            component_labels = {
                'timeline': 'Timeline',
                'role_scope': 'Role scope',
                'technical_depth': 'Technical depth',
                'impact': 'Demonstrated impact',
            }
            component_items = list(component_labels.items())
            for row_start in range(0, len(component_items), 2):
                component_columns = st.columns(2)
                for component_column, (component_key, component_label) in zip(
                    component_columns, component_items[row_start:row_start + 2]
                ):
                    component_score = float(components.get(component_key, 0) or 0)
                    component_column.metric(component_label, f"{component_score:g}/100")
                    component_column.progress(min(max(component_score, 0), 100) / 100)
            st.markdown("**Why this level was assigned**")
            for explanation in maturity.get('explanations', []):
                st.markdown(f"- {explanation}")

    completeness = profile.get('profile_completeness', {})
    if completeness:
        completion_score = completeness.get('score', 0)
        st.subheader("Profile completeness")
        st.progress(min(max(completion_score, 0), 100) / 100)
        st.caption(f"{completion_score}/100 · contact details · employment timeline · achievements · skill evidence · professional links")
        if completeness.get('missing_items'):
            with st.expander("Improve profile completeness"):
                for item in completeness['missing_items']:
                    st.markdown(f"- {item}")

    target_profiles = profile.get('target_role_profiles', [])
    if target_profiles:
        st.subheader("Target-role readiness")
        st.caption("Readiness combines relevant employment history with evidenced skills for each selected role.")
        target_columns = st.columns(min(len(target_profiles), 2))
        for index, role_profile in enumerate(target_profiles):
            with target_columns[index % len(target_columns)]:
                st.metric(
                    role_profile.get('target_role', 'Target Role'),
                    f"{role_profile.get('readiness_score', 0)}% ready",
                    delta=f"{role_profile.get('relevant_years', 0)} relevant years",
                    delta_color="off",
                )
                st.caption(f"Role-specific level: {role_profile.get('role_level', 'N/A')}")
                if role_profile.get('matched_skills'):
                    st.caption(f"Matched: {', '.join(role_profile['matched_skills'][:5])}")
                if role_profile.get('readiness_breakdown'):
                    with st.expander("Readiness evidence"):
                        for label, value in role_profile['readiness_breakdown'].items():
                            st.caption(f"{label.replace('_', ' ').title()}: {value:g}/100")

    employment_history = profile.get('employment_history', [])
    if employment_history:
        st.subheader("Professional timeline")
        st.caption(f"{len(employment_history)} employment records detected · expand each role to review the evidence")
        for job in employment_history:
            title = f"{job.get('role', 'Unknown Role')} · {job.get('company', 'Unknown Company')}"
            with st.expander(
                f"{title} — {job.get('start_date', '?')} to {job.get('end_date', '?')}"
            ):
                timeline_col1, timeline_col2 = st.columns(2)
                timeline_col1.metric("Duration", format_experience_duration(job.get('duration_years', 0)))
                timeline_col2.metric("Role scope", f"{job.get('role_scope_score', 0):g}/100")
                timeline_col3, timeline_col4 = st.columns(2)
                timeline_col3.metric("Impact", f"{job.get('impact_score', 0):g}/100")
                timeline_col4.metric("Tech evidence", f"{job.get('technology_evidence_score', 0):g}/100")
                st.caption(
                    f"{job.get('start_date', '?')} → {job.get('end_date', '?')} · "
                    f"{job.get('employment_type', 'full_time').replace('_', ' ').title()} · "
                    f"extraction confidence {job.get('confidence', 0):.0%}"
                )
                if job.get('skills_used'):
                    st.markdown(f"**Skills evidenced:** {', '.join(job['skills_used'])}")
                for responsibility in job.get('responsibilities', [])[:5]:
                    st.markdown(f"- {responsibility}")
    else:
        st.warning("No employment timeline was detected. Open the profile editor below to add your roles and dates.")

    with st.expander("✏️ Review and correct extracted profile"):
        st.caption("Corrections immediately refresh job matching, skill gaps, and learning recommendations.")
        contact_info = profile.get('contact_info', {})
        experience_info = profile.get('experience', {})
        flattened_skills = [
            item.get('skill', '')
            for category in profile.get('skills_by_category', {}).values()
            for item in category if isinstance(item, dict)
        ]
        history_rows = [
            {
                'Role': job.get('role', ''),
                'Company': job.get('company', ''),
                'Start': job.get('start_date', ''),
                'End': job.get('end_date', ''),
                'Duration Years': job.get('duration_years', 0),
                'Skills Used': ', '.join(job.get('skills_used', [])),
                'Responsibilities / Achievements': ' | '.join(
                    job.get('responsibilities', []) or job.get('achievements', [])
                ),
            }
            for job in employment_history
        ]
        history_frame = pd.DataFrame(
            history_rows,
            columns=[
                'Role', 'Company', 'Start', 'End', 'Duration Years',
                'Skills Used', 'Responsibilities / Achievements',
            ],
        )

        with st.form("profile_verification_form"):
            verify_col1, verify_col2, verify_col3 = st.columns(3)
            with verify_col1:
                verified_name = st.text_input("Name", value=contact_info.get('name') or '')
            with verify_col2:
                verified_email = st.text_input("Email", value=contact_info.get('email') or '')
            with verify_col3:
                verified_phone = st.text_input("Phone", value=contact_info.get('phone') or '')
            verified_years = st.number_input(
                "Total working years",
                min_value=0.0,
                max_value=50.0,
                value=float(experience_info.get('total_years', 0)),
                step=0.5,
                help="Use professional employment only; exclude education and personal projects.",
            )
            st.markdown("**Employment history**")
            edited_history = st.data_editor(
                history_frame,
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="verified_employment_history",
                column_config={
                    'Skills Used': st.column_config.TextColumn(
                        'Skills Used',
                        help='Comma-separated technologies used in this dated role.',
                        width='large',
                    ),
                    'Responsibilities / Achievements': st.column_config.TextColumn(
                        'Responsibilities / Achievements',
                        help='Separate responsibility or achievement statements with | or a new line.',
                        width='large',
                    ),
                },
            )
            verified_skills_text = st.text_area(
                "Verified skills (comma separated)",
                value=", ".join(flattened_skills),
                height=100,
            )
            save_profile = st.form_submit_button(
                "Save corrections and refresh analysis",
                type="primary",
                use_container_width=True,
            )

        if save_profile:
            analyzer = UltraIntelligentResumeAnalyzer()
            updated_profile = json.loads(json.dumps(profile, default=str))
            updated_contact = updated_profile.setdefault('contact_info', {})
            updated_contact.update({
                'name': verified_name.strip() or 'Candidate',
                'email': verified_email.strip() or None,
                'phone': verified_phone.strip() or None,
            })
            updated_experience = updated_profile.setdefault('experience', {})
            updated_experience.update({
                'total_years': float(verified_years),
                'seniority_level': analyzer.seniority_from_years(float(verified_years)),
                'timeline_seniority_level': analyzer.seniority_from_years(float(verified_years)),
                'career_stage': analyzer._determine_career_stage(float(verified_years)),
                'calculation_source': 'user_verified',
                'career_level_basis': 'hybrid_professional_evidence',
            })

            revised_history = []
            for row_index, row in enumerate(edited_history.to_dict('records')):
                role_text = clean_editor_text(row.get('Role'))
                company_text = clean_editor_text(row.get('Company'))
                start_text = clean_editor_text(row.get('Start'))
                end_text = clean_editor_text(row.get('End'))
                skills_text = clean_editor_text(row.get('Skills Used'))
                responsibility_text = clean_editor_text(
                    row.get('Responsibilities / Achievements')
                )
                duration_value = row.get('Duration Years')
                duration_years = (
                    0.0 if duration_value is None or pd.isna(duration_value)
                    else float(duration_value)
                )
                if not any([
                    role_text, company_text, start_text, end_text,
                    skills_text, responsibility_text, duration_years,
                ]):
                    continue
                previous = employment_history[row_index] if row_index < len(employment_history) else {}
                skills_used = [
                    skill.strip() for skill in skills_text.split(',')
                    if skill.strip()
                ]
                responsibilities = [
                    item.strip() for item in re.split(r'\s*(?:\||\n|;)\s*', responsibility_text)
                    if item.strip()
                ]
                achievements = [
                    item for item in responsibilities
                    if re.search(r'\d+(?:\.\d+)?%|\b\d+[KMB]\+?\b|[$€£]\s?\d+', item, re.IGNORECASE)
                ]
                revised_history.append({
                    **previous,
                    'role': role_text or 'Unknown Role',
                    'company': company_text or 'Unknown Company',
                    'start_date': start_text,
                    'end_date': end_text,
                    'duration_years': duration_years,
                    'start_year': analyzer._year_from_token(
                        start_text, datetime.now().year
                    ),
                    'end_year': analyzer._year_from_token(
                        end_text, datetime.now().year
                    ),
                    'skills_used': list(dict.fromkeys(skills_used)),
                    'responsibilities': responsibilities,
                    'achievements': achievements,
                    'confidence': 1.0,
                    'verification_status': 'user_verified',
                })
            updated_profile['employment_history'] = revised_history
            updated_profile['skills_by_category'] = rebuild_skills_from_user_input(
                analyzer,
                verified_skills_text,
                updated_profile.get('skills_by_category', {}),
            )
            updated_profile['total_skills'] = sum(
                len(items) for items in updated_profile['skills_by_category'].values()
            )
            updated_profile = analyzer.recompute_professional_experience(
                updated_profile,
                st.session_state.get('resume_text', ''),
            )
            updated_experience = updated_profile['experience']
            diversity = analyzer._analyze_skill_diversity(updated_profile['skills_by_category'])
            updated_profile['skill_diversity'] = diversity
            updated_profile['strengths'] = analyzer._derive_strengths(
                updated_profile['skills_by_category'],
                updated_experience,
                updated_profile.get('achievements', []),
            )
            updated_profile['profile_summary'] = analyzer._generate_profile_summary(
                updated_contact,
                updated_experience,
                updated_profile['skills_by_category'],
                updated_profile.get('achievements', []),
                diversity,
            )
            updated_profile['recommendations'] = analyzer._generate_recommendations({
                'contact_info': updated_contact,
                'experience': updated_experience,
                'skills_by_category': updated_profile['skills_by_category'],
                'skill_diversity': diversity,
            })
            target_roles = [role.strip() for role in keywords_input.split(',') if role.strip()]
            updated_profile['target_role_profiles'] = analyzer.build_target_role_profiles(
                updated_profile, target_roles
            )
            updated_profile['relevant_experience'] = {
                item['target_role']: item['relevant_years']
                for item in updated_profile['target_role_profiles']
            }
            updated_profile['profile_completeness'] = analyzer.calculate_profile_completeness(
                updated_profile
            )
            updated_profile['verification_status'] = 'user_verified'
            updated_profile['verified_at'] = datetime.now().isoformat()

            refreshed_matches, refreshed_gaps, refreshed_roadmap, refreshed_dependencies = (
                recompute_profile_dependent_outputs(
                    updated_profile,
                    st.session_state.get('scraped_jobs', []),
                    active_api_key or None,
                )
            )
            st.session_state['resume_profile'] = updated_profile
            st.session_state['matches'] = refreshed_matches
            st.session_state['gaps'] = refreshed_gaps
            st.session_state['roadmap'] = refreshed_roadmap
            st.session_state['dependency_chain'] = refreshed_dependencies
            optimizer = ResumeVersionOptimizer(storage_path=session_paths.resume_versions)
            version = optimizer.create_version(
                updated_profile,
                label="User Verified Profile",
                resume_text=st.session_state.get('resume_text', ''),
            )
            optimizer.score_version(version['version_id'], refreshed_matches)
            st.success("Profile corrections saved and dependent analysis refreshed.")
            st.rerun()
    
    st.markdown(
        '<div class="cc-section-intro"><div><h2>Supporting profile evidence</h2>'
        '<p>Open only the detail you need. The primary readiness signals remain visible above.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    if profile.get('profile_summary'):
        st.markdown(
            f'<div class="cc-insight-card"><strong>Profile interpretation</strong><br>'
            f'{escape(str(profile["profile_summary"]))}</div>',
            unsafe_allow_html=True,
        )

    diversity = profile.get('skill_diversity', {})
    evidenced_skills = [
        item
        for category in profile.get('skills_by_category', {}).values()
        for item in category
        if isinstance(item, dict) and item.get('evidence')
    ]
    with st.expander("Skills and professional evidence", expanded=False):
        if diversity:
            skill_left, skill_right = st.columns(2)
            skill_left.metric("Profile type", diversity.get('profile_type', 'N/A'))
            skill_left.metric("Strongest domain", diversity.get('strongest_category', 'N/A'))
            skill_right.metric("Skills identified", diversity.get('total_skills', 0))
            skill_right.metric("Skill categories", diversity.get('num_categories', 0))
            st.caption(diversity.get('recommendation', 'Continue developing your skill set.'))
        if evidenced_skills:
            evidence_rows = [
                {
                    'Skill': skill.get('skill'),
                    'Evidence confidence': round(skill.get('evidence_confidence', 0) * 100),
                    'Professional years': skill.get('professional_years', 0),
                    'Strongest evidence': (
                        skill.get('evidence', [{}])[0].get('type', 'resume mention')
                        .replace('_', ' ').title()
                    ),
                }
                for skill in sorted(
                    evidenced_skills,
                    key=lambda item: item.get('evidence_confidence', 0),
                    reverse=True,
                )[:20]
            ]
            st.dataframe(
                pd.DataFrame(evidence_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    'Evidence confidence': st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format='%d%%'
                    ),
                },
            )

    with st.expander("Strengths and demonstrated impact", expanded=False):
        strengths_col, impact_col = st.columns(2)
        with strengths_col:
            st.markdown("**Key strengths**")
            strengths = profile.get('strengths', [])
            if strengths:
                for strength in strengths:
                    st.markdown(f"- {strength}")
            else:
                st.caption("No strong evidence pattern was detected yet.")
        with impact_col:
            st.markdown("**Achievements**")
            achievements = profile.get('achievements', [])
            if achievements:
                for achievement in achievements[:5]:
                    st.markdown(
                        f"- {achievement.get('metric') or achievement.get('context', 'Achievement evidence')}"
                    )
            else:
                st.caption("Add quantified outcomes to strengthen impact evidence.")

    with st.expander("Contact details and next actions", expanded=False):
        contact_info = profile.get('contact_info', {})
        contact_col, action_col = st.columns([1, 2])
        with contact_col:
            st.markdown("**Contact and links**")
            st.write(contact_info.get('email') or 'Email not detected')
            st.write(contact_info.get('phone') or 'Phone not detected')
            for link in contact_info.get('links', []):
                st.markdown(f"[{link.get('type', 'Profile')}]({link.get('url', '#')})")
        with action_col:
            st.markdown("**Prioritized next actions**")
            recommendations = profile.get('recommendations', [])
            if recommendations:
                for rec in recommendations:
                    st.markdown(
                        f"**{rec.get('priority', 'Medium')} · {rec.get('category', 'General')}** — "
                        f"{rec.get('suggestion', '')}"
                    )
                    st.caption(rec.get('reasoning', ''))
            else:
                st.caption("No additional profile corrections are currently recommended.")

    st.markdown('<div id="career-tools"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cc-section-intro"><div><h2>Career tools</h2><p>Move from evidence to action without losing your place in the profile review.</p></div></div>',
        unsafe_allow_html=True,
    )

    # Task-oriented navigation keeps related tools together without crowding one row.
    tab1, tab2, growth_area, applications_area, tab5, tab6 = st.tabs([
        "Profile insights",
        "Job matches",
        "Growth plan",
        "Applications",
        "Interview",
        "Market insights",
    ])
    with growth_area:
        tab3, tab7 = st.tabs(["Learning roadmap", "Skill graph"])
    with applications_area:
        tab4, tab8 = st.tabs(["Cover letter", "Resume lab"])
    
    # === TAB 1: PROFILE ===
    with tab1:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("Skill distribution")
            skill_radar_path = session_paths.output / "visual_skill_radar.png"
            if skill_radar_path.exists():
                st.image(str(skill_radar_path), caption="Skill Radar Chart")
            else:
                st.info("Not enough data for Radar Chart.")
                
        with col2:
            st.subheader("Verified market demand")
            market_wordcloud_path = session_paths.output / "visual_market_wordcloud.png"
            if market_wordcloud_path.exists():
                st.image(str(market_wordcloud_path), caption="Trending Keywords")
            else:
                st.info("A market word cloud appears when verified full job pages are available.")
                
    # === TAB 2: JOB MATCHES ===
    with tab2:
        st.header("Job matches", divider="violet")
        st.caption("Compare fit and listing reliability together. Verified postings rank ahead of provisional snippets.")
        
        if matches:
            verified_count = sum(m.get('data_quality') == 'verified_job_page' for m in matches)
            partial_count = sum(m.get('data_quality') == 'search_snippet_partial' for m in matches)
            demo_count = sum(m.get('data_quality') == 'synthetic_demo' for m in matches)
            live_matches = [
                match for match in matches
                if match.get('data_quality') != 'synthetic_demo'
            ]
            identified_company_count = sum(
                company_identity_details(match)['source'] != 'not_disclosed'
                for match in live_matches
            )
            quality_col1, quality_col2 = st.columns(2)
            quality_col1.metric("Verified postings", verified_count, help="Complete full job pages")
            quality_col2.metric("Provisional snippets", partial_count, help="Page access was blocked or incomplete")
            quality_col3, quality_col4 = st.columns(2)
            quality_col3.metric("Demo examples", demo_count, help="Synthetic fallback; not a live vacancy")
            quality_col4.metric(
                "Employers identified",
                f"{identified_company_count}/{len(live_matches)}",
                help="Live employer names recovered from structured pages, listing cards, search evidence, or public URLs; demo records are excluded",
            )

            with st.expander("What does listing quality mean?"):
                st.markdown("""
                | Listing quality | What was retrieved | How to use it |
                |---|---|---|
                | **● Verified** | Complete structured job posting | Suitable for matching and market intelligence |
                | **◐ Partial** | Search-result snippet only | Provisional match; score capped at 60%; excluded from market statistics |
                | **○ Demo** | Synthetic example | Product demonstration only; never treated as market evidence |
                """)

            filter_col1, filter_col2 = st.columns([1, 2])
            with filter_col1:
                quality_filter = st.selectbox(
                    "Listing quality",
                    ["All listings", "Verified only", "Partial only", "Demo only"],
                )
            with filter_col2:
                minimum_score = st.slider(
                    "Minimum match score",
                    min_value=0,
                    max_value=100,
                    value=0,
                    step=5,
                    format="%d%%",
                )

            quality_filter_map = {
                "Verified only": "verified_job_page",
                "Partial only": "search_snippet_partial",
                "Demo only": "synthetic_demo",
            }
            selected_quality = quality_filter_map.get(quality_filter)
            visible_matches = [
                match for match in matches
                if (not selected_quality or match.get('data_quality') == selected_quality)
                and match.get('overall_score', 0) * 100 >= minimum_score
            ]

            df_data = []
            for m in visible_matches:
                skill_match = m.get('skill_match', {})
                missing = skill_match.get('missing_required', [])
                quality = job_quality_details(m)
                company_identity = company_identity_details(m)
                df_data.append({
                    "Match": round(m.get('overall_score', 0) * 100),
                    "Listing quality": quality['badge'],
                    "Role": m.get('job_title', 'N/A'),
                    "Company": m.get('company') or 'Employer not disclosed',
                    "Employer evidence": company_identity['short'],
                    "Location": m.get('location', 'N/A'),
                    "Source": m.get('source', 'Unknown'),
                    "Top skill gaps": ", ".join(missing[:3]) or "No major gaps detected",
                    "Job page": m.get('url') if m.get('url') not in ('', '#') else None,
                })

            if visible_matches:
                st.subheader("Recommended roles")
                st.caption("Employer evidence is shown separately from listing quality so inferred identities remain transparent.")
                for match in visible_matches[:5]:
                    quality = job_quality_details(match)
                    company_identity = company_identity_details(match)
                    company_name = match.get('company') or 'Employer not disclosed'
                    matched_skills = [
                        item.get('skill', '')
                        for item in match.get('skill_match', {}).get('matched_required', [])
                        if isinstance(item, dict) and item.get('skill')
                    ]
                    missing_skills = match.get('skill_match', {}).get('missing_required', [])
                    company_confidence_note = (
                        f" · {company_identity['confidence_percent']}% confidence"
                        if company_identity['confidence'] else ""
                    )
                    with st.container(border=True):
                        role_col, score_col = st.columns([4, 1])
                        with role_col:
                            st.markdown(
                                f'<h3 class="cc-match-heading">{escape(str(match.get("job_title", "Role")))}</h3>'
                                f'<div class="cc-match-company">{escape(str(company_name))}</div>'
                                f'<div class="cc-match-meta">{escape(str(match.get("location", "Location not stated")))} · '
                                f'{escape(str(match.get("source", "Source not stated")))} · {escape(quality["label"])}</div>'
                                f'<span class="cc-match-note">Employer: {escape(company_identity["short"])}'
                                f'{company_confidence_note}</span>',
                                unsafe_allow_html=True,
                            )
                            if matched_skills:
                                st.caption(f"Matched skills: {', '.join(matched_skills[:5])}")
                            st.caption(
                                f"Priority gaps: {', '.join(missing_skills[:4]) or 'No major gaps detected'}"
                            )
                        with score_col:
                            st.metric("Match", f"{match.get('overall_score', 0):.0%}")
                            st.caption(quality['badge'])
                            if match.get('score_capped'):
                                st.caption("Score capped at 60%")
                            if match.get('url') not in ('', '#', None):
                                st.link_button("Open job", match['url'])

                        with st.expander("View evidence and score breakdown"):
                            st.caption(company_identity['label'])
                            st.caption(quality['explanation'])
                            partial_detail = readable_partial_reason(match.get('partial_reason'))
                            if partial_detail:
                                st.warning(partial_detail)
                            detail_col1, detail_col2, detail_col3 = st.columns(3)
                            detail_col1.metric("Skill fit", f"{match.get('skill_match', {}).get('score', 0):.0%}")
                            detail_col2.metric("Title fit", f"{match.get('title_match', {}).get('score', 0):.0%}")
                            detail_col3.metric("Experience fit", f"{match.get('experience_match', {}).get('score', 0):.0%}")

                with st.expander("Compare all matching roles in a table", expanded=False):
                    st.dataframe(
                        pd.DataFrame(df_data),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Match": st.column_config.ProgressColumn(
                                "Match",
                                help="Overall fit from skills, title, and experience",
                                min_value=0,
                                max_value=100,
                                format="%d%%",
                            ),
                            "Listing quality": st.column_config.TextColumn(
                                help="Whether the full page, a search snippet, or demo data was used",
                                width="medium",
                            ),
                            "Employer evidence": st.column_config.TextColumn(
                                help="Where the displayed company name was recovered from",
                                width="medium",
                            ),
                            "Role": st.column_config.TextColumn(width="large"),
                            "Company": st.column_config.TextColumn(width="medium"),
                            "Top skill gaps": st.column_config.TextColumn(width="large"),
                            "Job page": st.column_config.LinkColumn(
                                "Job page",
                                display_text="Open role ↗",
                            ),
                        },
                    )
            else:
                st.info("No roles match the current quality and score filters.")

            st.divider()

            with st.expander("Create a tailored resume for a role", expanded=False):
                st.caption("Choose a role, review its evidence first, then generate an ATS-focused PDF.")
                job_list = [f"{m['company']} — {m['job_title']}" for m in matches]
                selected_idx = st.selectbox(
                    "Target role",
                    range(len(job_list)),
                    format_func=lambda x: job_list[x],
                )

                if st.button("Generate tailored resume PDF", type="primary"):
                    target_job = matches[selected_idx]
                    active_key = active_api_key
                    if not active_key:
                        st.error("A Groq API key is required for AI resume tailoring.")
                        st.stop()

                    with st.status("Tailoring resume...", expanded=True) as status:
                        status.write("Rewriting resume content for the selected evidence")
                        tailored_data = tailor_resume(
                            st.session_state['resume_profile'],
                            f"{target_job['job_title']} at {target_job['company']}. Skills: {target_job.get('raw_text', '')}",
                            active_key,
                        )
                        status.write("Rendering the PDF")
                        pdf_bytes = create_resume_pdf(tailored_data)
                        status.update(label="Tailored resume ready", state="complete", expanded=False)
                        st.success(f"Resume tailored for {target_job['company']}.")
                        st.download_button(
                            label="Download tailored resume",
                            data=pdf_bytes,
                            file_name=f"Resume_{target_job['company']}.pdf",
                            mime="application/pdf",
                        )
        else:
            st.warning("No matches found.")
        
    # === TAB 3: ROADMAP ===
    with tab3:
        st.header("Learning roadmap", divider="violet")
        st.caption("A dependency-aware plan built from the most important gaps in your current target market.")
        
        if roadmap and 'detailed_resources' in roadmap:
            for res in roadmap['detailed_resources']:
                with st.expander(f"📚 Learn: {res['skill']} ({res.get('estimated_time', 'N/A')})"):
                    c1, c2 = st.columns([2, 1])
                    with c1:
                        st.markdown(f"**Strategy:** {res.get('strategy_tip', '')}")
                        st.markdown(f"**Project Idea:** {res.get('recommended_project', '')}")
                    with c2:
                        st.info(f"**Difficulty:** {res.get('difficulty', 'Medium')}")
                        
                    st.markdown("**Top Resources:**")
                    for course in res.get('online_courses', [])[:2]:
                        st.markdown(f"- [{course['name']}]({course['url']})")
        else:
            st.info("Roadmap generation pending or failed.")

    # === TAB 4: COVER LETTER ===
    with tab4:
        st.header("Cover letter", divider="violet")
        st.caption("Draft from your verified profile and the selected job evidence, then review every claim before use.")
        
        if matches:
            # Dropdown to select job
            job_options = {f"{m['company']} - {m['job_title']}": m for m in matches[:10]}
            selected_job_name = st.selectbox("Select a Job to Apply for:", list(job_options.keys()))
            
            if st.button("✨ Draft Cover Letter (Agentic Mode)", type="primary"):
        
                # Check Logic
                if not st.session_state.get('resume_text'):
                    st.error("Please analyze your resume first.")
                elif not active_api_key:
                    st.error("Please provide a Groq API Key in the sidebar.")
                else:
                    # Get the key (either from input or env)
                    active_key = active_api_key
                    
                    selected_job = job_options[selected_job_name]
                    
                    with st.status("🤖 AI Agent Working...", expanded=True) as status:
                        
                        # 1. INITIALIZE THE GRAPH (The Fix)
                        status.write("⚙️ Spinning up AI Agents...")
                        try:
                            agent_app = init_agent_graph(active_key)
                        except Exception as e:
                            st.error(f"Failed to initialize AI: {e}")
                            st.stop()
                        
                        # 2. Setup Input State
                        initial_state = {
                            "company_name": selected_job.get('company', 'the company'),
                            "job_title": selected_job.get('job_title', 'the role'),
                            "job_description": "See matched skills context.", 
                            "resume_text": st.session_state['resume_text'],
                            "research_data": "",
                            "cover_letter": ""
                        }
                        
                        # 3. Run the Graph
                        status.write("🕵️ Researching Company Culture & News...")
                        result = agent_app.invoke(initial_state)
                        
                        status.write("✍️ Drafting Personalized Letter...")
                        final_letter = result['cover_letter']
                        
                        status.update(label="✅ Draft Complete!", state="complete", expanded=False)
                        
                        # 4. Display Result
                        st.subheader("Agent-Generated Letter")
                        st.caption(f"Incorporating research on: {result['company_name']}")
                        st.text_area("Edit your letter:", value=final_letter, height=500)
                        
                        st.download_button(
                            label="📥 Download .txt",
                            data=final_letter,
                            file_name="Agentic_Cover_Letter.txt",
                            mime="text/plain"
                        )
        else:
            st.warning("Please run analysis to find jobs first.")
    
    # === TAB 5: ENHANCED MOCK INTERVIEW ===
    with tab5:
        st.header("Mock interview", divider="violet")
        st.caption("Practise a role-specific interview with adjustable focus, difficulty, speech feedback, and optional camera analytics.")
        
        active_key = active_api_key
        if not active_key:
            st.warning("⚠️ Enter a Groq API Key to start an interview. Other analysis tabs remain available.")

        # State Management
        if 'interview_active' not in st.session_state: 
            st.session_state.interview_active = False
        if 'interview_history' not in st.session_state: 
            st.session_state.interview_history = []
        if 'last_processed_audio' not in st.session_state: 
            st.session_state.last_processed_audio = None
        if 'current_audio_path' not in st.session_state: 
            st.session_state.current_audio_path = None
        if 'selected_interview_job' not in st.session_state:
            st.session_state.selected_interview_job = None
        if 'interview_config' not in st.session_state:
            st.session_state.interview_config = {
                'focus': 'balanced',
                'difficulty': 'medium'
            }
        # NEW: Performance scoring state
        if 'interview_scores' not in st.session_state:
            st.session_state.interview_scores = []
        if 'speech_metrics' not in st.session_state:
            st.session_state.speech_metrics = []
        if 'camera_enabled' not in st.session_state:
            st.session_state.camera_enabled = False
        if 'show_session_report' not in st.session_state:
            st.session_state.show_session_report = False
        if 'session_report_data' not in st.session_state:
            st.session_state.session_report_data = None

        camera_runtime = (
            load_camera_runtime() if st.session_state.camera_enabled else None
        )
        camera_feature_available = bool(
            camera_runtime and camera_runtime.get('available')
        )
        camera_unavailable_reason = (
            camera_runtime.get('reason', '') if camera_runtime else ''
        )
        
        interviewer = None
        if active_key:
            try:
                interviewer = MockInterviewer(api_key=active_key, audio_dir=session_paths.audio)
            except Exception as e:
                st.error(f"Init Error: {e}")
        elif st.session_state.interview_active:
            st.session_state.interview_active = False

        # Helper: Cleanup
        def cleanup_old_audio():
            if st.session_state.current_audio_path and os.path.exists(st.session_state.current_audio_path):
                try:
                    os.remove(st.session_state.current_audio_path)
                except:
                    pass

        # --- SCENE 1: CONFIGURATION & START ---
        if not st.session_state.interview_active:
            
            # === JOB SELECTION ===
            st.subheader("📋 Step 1: Select Target Position")
            
            if matches and len(matches) > 0:
                # Create job options
                job_options = {}
                for idx, m in enumerate(matches[:10]):
                    job_label = f"{m.get('company', 'Unknown')} - {m.get('job_title', 'Position')}"
                    match_score = m.get('overall_score', 0)
                    job_options[job_label] = {
                        'company': m.get('company', ''),
                        'title': m.get('job_title', ''),
                        'description': m.get('raw_text', '')[:2000],
                        'score': match_score
                    }
                
                # Add generic option
                job_options["🎯 AI Engineer (Generic Interview)"] = {
                    'company': '',
                    'title': 'AI Engineer',
                    'description': 'General AI/ML engineering interview',
                    'score': 0
                }
                
                selected_job_label = st.selectbox(
                    "Choose a position:",
                    list(job_options.keys()),
                    help="Select a specific job for tailored interview questions"
                )
                
                selected_job_data = job_options[selected_job_label]
                
                # Display job details
                if selected_job_data['company']:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.info(f"**Company:** {selected_job_data['company']}  \n**Role:** {selected_job_data['title']}")
                    with col2:
                        st.metric("Match", f"{selected_job_data['score']:.0%}")
            else:
                st.info("💡 No job matches found. Starting with generic AI Engineer interview.")
                selected_job_data = {
                    'company': '',
                    'title': 'AI Engineer',
                    'description': 'General AI/ML engineering interview',
                    'score': 0
                }
            
            st.divider()
            
            # === INTERVIEW CONFIGURATION ===
            st.subheader("⚙️ Step 2: Configure Interview Settings")
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown("**Interview Focus**")
                focus_option = st.radio(
                    "Select primary focus:",
                    options=["balanced", "behavioral", "technical"],
                    format_func=lambda x: {
                        "balanced": "⚖️ Balanced (50% Technical / 50% Behavioral)",
                        "behavioral": "💬 Behavioral (80% Behavioral / 20% Technical)",
                        "technical": "💻 Technical (90% Technical / 10% Behavioral)"
                    }[x],
                    help="Choose what aspect of the interview to emphasize",
                    key="focus_radio"
                )
                
                # Description
                focus_descriptions = {
                    "balanced": "Alternates between technical and behavioral questions. Tests both hard and soft skills.",
                    "behavioral": "Focuses on leadership, teamwork, communication, and past experiences. Great for management roles.",
                    "technical": "Deep technical deep-dives into ML algorithms, system design, and coding. For IC roles."
                }
                st.caption(focus_descriptions[focus_option])
            
            with col_b:
                st.markdown("**Difficulty Level**")
                difficulty_option = st.radio(
                    "Select experience level:",
                    options=["entry", "medium", "senior", "staff"],
                    format_func=lambda x: {
                        "entry": "🌱 Entry Level (0-2 years)",
                        "medium": "🚀 Mid Level (2-5 years)",
                        "senior": "⭐ Senior (5-10 years)",
                        "staff": "👑 Staff/Principal (10+ years)"
                    }[x],
                    help="Match your current experience level",
                    key="difficulty_radio"
                )
                
                # Description
                difficulty_descriptions = {
                    "entry": "Fundamentals, basic concepts, willingness to learn. Academic projects.",
                    "medium": "Practical implementation, debugging, system design basics. Real-world projects.",
                    "senior": "Architecture, scalability, trade-offs. Leadership and mentoring.",
                    "staff": "Multi-system architecture, org-wide impact. Strategic vision."
                }
                st.caption(difficulty_descriptions[difficulty_option])
            
            # Save config
            st.session_state.interview_config = {
                'focus': focus_option,
                'difficulty': difficulty_option
            }
            
            st.divider()
            
            # === INTERVIEW PREVIEW ===
            st.subheader("📖 What to Expect")
            
            preview_col1, preview_col2 = st.columns(2)
            
            with preview_col1:
                st.markdown("**Interview Structure:**")
                if difficulty_option == "entry":
                    st.markdown("""
                    - Rounds 1-2: Introduction & basic concepts
                    - Rounds 3-5: Fundamental technical/behavioral
                    - Rounds 6-8: Applied scenarios
                    - Rounds 9+: Learning mindset questions
                    """)
                elif difficulty_option in ["senior", "staff"]:
                    st.markdown("""
                    - Rounds 1-2: Background & leadership intro
                    - Rounds 3-5: System design & architecture
                    - Rounds 6-8: Strategic decisions & trade-offs
                    - Rounds 9+: Org-level impact & vision
                    """)
                else:
                    st.markdown("""
                    - Rounds 1-2: Warm-up & introduction
                    - Rounds 3-5: Core technical/behavioral
                    - Rounds 6-8: Problem-solving deep-dive
                    - Rounds 9+: Advanced scenarios
                    """)
            
            with preview_col2:
                st.markdown("**Sample Topics:**")
                if focus_option == "behavioral":
                    st.markdown("""
                    - Leadership & team collaboration
                    - Conflict resolution
                    - Project management
                    - Stakeholder communication
                    - Learning from failure
                    """)
                elif focus_option == "technical":
                    st.markdown("""
                    - ML algorithms & deep learning
                    - System design & architecture
                    - MLOps & deployment
                    - Code optimization
                    - Real-world debugging
                    """)
                else:
                    st.markdown("""
                    - Technical problem-solving
                    - Team collaboration
                    - System design basics
                    - Communication skills
                    - Project delivery
                    """)
            
            st.divider()
            
            # === CAMERA TOGGLE ===
            st.subheader("Step 3. Camera feedback (optional)")
            camera_toggle = st.toggle(
                "Enable camera feedback",
                value=st.session_state.camera_enabled,
                help="Loads optional camera dependencies and analyzes eye contact, posture, expressions, and fidgeting.",
            )
            st.session_state.camera_enabled = camera_toggle
            if camera_toggle and camera_feature_available:
                st.caption(
                    "Camera feedback includes eye contact, posture, facial expression, "
                    "fidgeting, and attention signals."
                )
            elif camera_toggle:
                st.info(
                    "Camera monitoring is optional and currently unavailable. The interview "
                    "will continue with content and speech scoring."
                )
                with st.expander("Camera setup details"):
                    st.code(camera_unavailable_reason or "No compatible camera backend was detected.")
                    st.caption(
                        "Install the pinned requirements. This project uses the MediaPipe "
                        "Solutions Face Mesh and Pose APIs."
                    )
                st.session_state.camera_enabled = False
            else:
                st.caption(
                    "Camera libraries stay unloaded. Interview scoring will use content and speech only."
                )
            
            st.divider()
            
            # === START BUTTON ===
            st.info("💡 **Pro Tip:** Have specific examples from your experience ready. Use the STAR method for behavioral questions (Situation, Task, Action, Result).")
            
            if st.button(
                "🚀 Start Interview Session",
                type="primary",
                use_container_width=True,
                disabled=interviewer is None,
            ):
                st.session_state.interview_active = True
                st.session_state.selected_interview_job = selected_job_data
                
                with st.spinner("Initializing AI interviewer..."):
                    # Generate personalized greeting
                    greeting = interviewer.generate_initial_greeting(
                        target_role=selected_job_data['title'],
                        company_name=selected_job_data['company'],
                        job_description=selected_job_data['description'],
                        interview_focus=st.session_state.interview_config['focus'],
                        difficulty=st.session_state.interview_config['difficulty']
                    )
                    
                    st.session_state.interview_history = [{
                        "role": "assistant", 
                        "content": greeting['question'],
                        "sample_answer": greeting['sample_answer']
                    }]
                    
                    # Generate audio
                    cleanup_old_audio()
                    new_path = interviewer.text_to_speech(greeting['question'])
                    
                    if new_path:
                        st.session_state.current_audio_path = new_path
                    else:
                        st.warning("Audio generation had issues, but interview will continue.")
                
                st.rerun()

        # --- SCENE 2: SESSION REPORT (after exit) ---
        elif st.session_state.show_session_report and st.session_state.session_report_data:
            report = st.session_state.session_report_data
            
            st.header("📊 Interview Session Report")
            st.divider()
            
            # === Overall Grade ===
            grade_col1, grade_col2, grade_col3, grade_col4 = st.columns(4)
            with grade_col1:
                st.metric("Overall Grade", report.get('grade', 'N/A'))
            with grade_col2:
                st.metric("Average Score", f"{report.get('avg_overall_score', 0)}/100")
            with grade_col3:
                st.metric("Questions Answered", report.get('total_questions', 0))
            with grade_col4:
                trend_label = "📈 Improving" if report.get('improving') else "📉 Declining"
                st.metric("Trend", trend_label)
            
            st.divider()
            
            # === Score Trend Chart ===
            score_trend = report.get('score_trend', [])
            if score_trend and len(score_trend) > 1:
                st.subheader("📈 Score Trend Across Questions")
                import plotly.graph_objects as go
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(range(1, len(score_trend) + 1)),
                    y=score_trend,
                    mode='lines+markers',
                    name='Score',
                    line=dict(color='#00d4ff', width=3),
                    marker=dict(size=10)
                ))
                fig.update_layout(
                    xaxis_title="Question #",
                    yaxis_title="Score (0-100)",
                    yaxis=dict(range=[0, 100]),
                    template="plotly_dark",
                    height=300,
                    margin=dict(t=20, b=40)
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # === Dimension Averages ===
            dim_avgs = report.get('dimension_averages', {})
            if dim_avgs:
                st.subheader("🎯 Performance by Dimension")
                dim_cols = st.columns(len(dim_avgs))
                for idx, (dim_name, dim_val) in enumerate(dim_avgs.items()):
                    with dim_cols[idx]:
                        st.metric(dim_name.replace('_', ' ').title(), f"{dim_val}/100")
            
            st.divider()
            
            # === Strengths & Improvements ===
            s_col, i_col = st.columns(2)
            with s_col:
                st.subheader("💪 Top Strengths")
                for s in report.get('strengths', []):
                    st.success(f"✅ {s}")
            with i_col:
                st.subheader("📌 Areas to Improve")
                for imp in report.get('improvements', []):
                    st.warning(f"⚡ {imp}")
            
            st.divider()
            
            # === Speech Summary ===
            speech_sum = report.get('speech_summary', {})
            if speech_sum:
                st.subheader("🗣️ Speech Analytics Summary")
                sp_col1, sp_col2, sp_col3 = st.columns(3)
                with sp_col1:
                    avg_wpm = speech_sum.get('avg_wpm', 0)
                    wpm_status = "✅" if 130 <= avg_wpm <= 170 else "⚠️"
                    st.metric("Avg. Speaking Pace", f"{avg_wpm} WPM {wpm_status}")
                with sp_col2:
                    st.metric("Total Filler Words", speech_sum.get('total_fillers', 0))
                with sp_col3:
                    most_filler = speech_sum.get('most_common_filler', 'N/A')
                    st.metric("Most Common Filler", f'"{most_filler}"' if most_filler else "None")
            
            # === Body Language Summary ===
            body_sum = report.get('body_language_summary', {})
            if body_sum and report.get('has_camera_data'):
                st.subheader("📸 Body Language Summary")
                bl_col1, bl_col2, bl_col3 = st.columns(3)
                with bl_col1:
                    st.metric("Eye Contact", f"{body_sum.get('eye_contact_pct', 0)}%")
                with bl_col2:
                    st.metric("Posture Score", f"{body_sum.get('posture_avg', 0)}/100")
                with bl_col3:
                    st.metric("Composure", f"{body_sum.get('composure_avg', 0)}/100")
            
            st.divider()
            
            # === Back to Interview / New Session ===
            if st.button("🔄 Start New Interview", type="primary", use_container_width=True):
                st.session_state.show_session_report = False
                st.session_state.session_report_data = None
                st.session_state.interview_scores = []
                st.session_state.speech_metrics = []
                st.rerun()
        
        # --- SCENE 3: ACTIVE INTERVIEW ---
        elif st.session_state.interview_active:
            # ✅ FIX: Add null safety checks
            job_context = st.session_state.selected_interview_job
            config = st.session_state.interview_config
            
            # ✅ FIX: Provide default values if job_context is None
            if job_context is None:
                job_context = {
                    'company': '',
                    'title': 'AI Engineer',
                    'description': 'General AI/ML engineering interview',
                    'score': 0
                }
                st.session_state.selected_interview_job = job_context
            
            # ✅ FIX: Provide default config if None
            if config is None:
                config = {
                    'focus': 'balanced',
                    'difficulty': 'medium'
                }
                st.session_state.interview_config = config
            
            # Initialize scoring engines
            speech_analyzer = SpeechAnalyzer()
            interview_scorer = InterviewScorer()
            
            # === HEADER ===
            if job_context.get('company'):
                st.info(f"🎯 **Interviewing for**: {job_context['title']} at {job_context['company']}")
            else:
                st.info(f"🎯 **Position**: {job_context.get('title', 'AI Engineer')} (Generic Interview)")
            
            # Show config badges
            col_info1, col_info2, col_info3, col_info4 = st.columns(4)
            with col_info1:
                focus_emoji = {"balanced": "⚖️", "behavioral": "💬", "technical": "💻"}
                current_focus = config.get('focus', 'balanced')
                st.caption(f"{focus_emoji.get(current_focus, '⚖️')} Focus: **{current_focus.title()}**")
            with col_info2:
                diff_emoji = {"entry": "🌱", "medium": "🚀", "senior": "⭐", "staff": "👑"}
                current_diff = config.get('difficulty', 'medium')
                st.caption(f"{diff_emoji.get(current_diff, '🚀')} Level: **{current_diff.title()}**")
            with col_info3:
                round_num = len(st.session_state.interview_history) // 2 + 1
                st.caption(f"🔴 **Round {round_num}**")
            with col_info4:
                if st.session_state.interview_scores:
                    latest_score = st.session_state.interview_scores[-1].get('overall_score', 0)
                    latest_grade = st.session_state.interview_scores[-1].get('grade', '-')
                    st.caption(f"📊 Last: **{latest_score}/100 ({latest_grade})**")
                else:
                    st.caption("📊 Score: **—**")
            
            st.divider()
            
            # === TOOLBAR ===
            col_a, col_b, col_c = st.columns([3, 1, 1])
            with col_a: 
                st.caption("🔴 Live Session Active")
            with col_b:
                if st.button("🔄 Restart", help="Keep settings, restart conversation"):
                    cleanup_old_audio()
                    st.session_state.interview_history = []
                    st.session_state.last_processed_audio = None
                    st.session_state.current_audio_path = None
                    st.session_state.interview_scores = []
                    st.session_state.speech_metrics = []
                    
                    # Regenerate greeting
                    greeting = interviewer.generate_initial_greeting(
                        target_role=job_context.get('title', 'AI Engineer'),
                        company_name=job_context.get('company', ''),
                        job_description=job_context.get('description', ''),
                        interview_focus=config.get('focus', 'balanced'),
                        difficulty=config.get('difficulty', 'medium')
                    )
                    st.session_state.interview_history = [{
                        "role": "assistant", 
                        "content": greeting['question'],
                        "sample_answer": greeting['sample_answer']
                    }]
                    new_path = interviewer.text_to_speech(greeting['question'])
                    st.session_state.current_audio_path = new_path
                    st.rerun()
            with col_c: 
                if st.button("❌ Exit"):
                    # Generate session report before exiting
                    if st.session_state.interview_scores:
                        report = interview_scorer.get_session_report(st.session_state.interview_scores)
                        st.session_state.session_report_data = report
                        st.session_state.show_session_report = True
                    
                    cleanup_old_audio()
                    st.session_state.interview_active = False
                    st.session_state.interview_history = []
                    st.session_state.current_audio_path = None
                    st.session_state.selected_interview_job = None
                    st.rerun()

            # === TWO-COLUMN LAYOUT: Chat + Analytics Sidebar ===
            chat_col, analytics_col = st.columns([3, 1])
            
            with analytics_col:
                # --- Camera Feed ---
                if st.session_state.camera_enabled and camera_feature_available:
                    st.markdown("##### 📸 Camera Monitor")
                    ctx = camera_runtime['streamer'](
                        key="interview-camera",
                        mode=camera_runtime['mode'].SENDRECV,
                        video_processor_factory=camera_runtime['processor'],
                        media_stream_constraints={"video": True, "audio": False},
                        async_processing=True,
                    )
                
                # --- Live Metrics Sidebar ---
                st.markdown("##### 📊 Live Metrics")
                
                if st.session_state.interview_scores:
                    latest = st.session_state.interview_scores[-1]
                    
                    st.metric("Score", f"{latest.get('overall_score', 0)}/100", 
                             delta=f"{latest.get('grade', '')}")
                    
                    # Mini score breakdown
                    st.caption("**Content:** " + "█" * (latest.get('content_score', 0) // 10) + f" {latest.get('content_score', 0)}")
                    st.caption("**Speech:** " + "█" * (latest.get('speech_score', 0) // 10) + f" {latest.get('speech_score', 0)}")
                    st.caption("**Structure:** " + "█" * (latest.get('structure_score', 0) // 10) + f" {latest.get('structure_score', 0)}")
                    
                    if latest.get('has_camera'):
                        st.caption("**Body Lang:** " + "█" * ((latest.get('body_language_score') or 0) // 10) + f" {latest.get('body_language_score', 0)}")
                
                if st.session_state.speech_metrics:
                    last_speech = st.session_state.speech_metrics[-1]
                    st.divider()
                    st.caption(f"🗣️ Pace: **{last_speech.get('words_per_minute', 0)} WPM**")
                    st.caption(f"🔤 Fillers: **{last_speech.get('filler_word_count', 0)}**")
                    if last_speech.get('star_structure_detected'):
                        st.caption("⭐ STAR method detected!")
                
                # Score trend mini chart
                if len(st.session_state.interview_scores) > 1:
                    st.divider()
                    st.markdown("##### 📈 Trend")
                    trend_data = [s.get('overall_score', 0) for s in st.session_state.interview_scores]
                    st.line_chart(trend_data, height=120)

            with chat_col:
                # === AUDIO PLAYER ===
                if st.session_state.current_audio_path and os.path.exists(st.session_state.current_audio_path):
                    st.audio(
                        st.session_state.current_audio_path, 
                        format="audio/mp3", 
                        autoplay=True
                    )

                # === CHAT HISTORY ===
                chat_container = st.container()
                with chat_container:
                    for idx, message in enumerate(st.session_state.interview_history):
                        with st.chat_message(message["role"]):
                            st.write(message["content"])
                            
                            # Sample Answer
                            if message["role"] == "assistant" and "sample_answer" in message:
                                with st.expander("💡 View Sample Answer / Hint"):
                                    st.info(message["sample_answer"])
                            
                            # Per-answer score card (for user messages)
                            if message["role"] == "user" and "score" in message:
                                score_data = message["score"]
                                with st.expander(f"📊 Answer Score: {score_data.get('overall_score', 0)}/100 ({score_data.get('grade', '-')})"):
                                    # Score bars
                                    score_items = [
                                        ("Content Relevance", score_data.get('content_relevance', 0)),
                                        ("Technical Depth", score_data.get('technical_depth', 0)),
                                        ("Communication", score_data.get('communication_clarity', 0)),
                                        ("Speech Pace", score_data.get('speech_pace', 0)),
                                        ("Filler Control", score_data.get('filler_control', 0)),
                                    ]
                                    if score_data.get('has_camera'):
                                        score_items.append(("Eye Contact", score_data.get('eye_contact', 0)))
                                        score_items.append(("Body Language", score_data.get('body_language', 0)))
                                    
                                    for label, val in score_items:
                                        bar = "█" * (val // 10) + "░" * (10 - val // 10)
                                        st.caption(f"{label}: {bar} **{val}**")
                                    
                                    # WPM and fillers
                                    wpm = score_data.get('words_per_minute', 0)
                                    fillers = score_data.get('filler_word_count', 0)
                                    star = "✅" if score_data.get('star_detected') else "❌"
                                    st.caption(f"🗣️ {wpm} WPM | 🔤 {fillers} fillers | ⭐ STAR: {star}")
                                    
                                    st.success(f"💪 **Strength:** {score_data.get('top_strength', '')}")
                                    st.warning(f"📌 **Improve:** {score_data.get('improvement_area', '')}")
                                    if score_data.get('feedback_summary'):
                                        st.info(f"🤖 {score_data['feedback_summary']}")

                # === AUDIO INPUT ===
                if hasattr(st, 'audio_input'):
                    audio_value = st.audio_input("🎙️ Record your answer")
                else:
                    st.error("Please upgrade Streamlit to the latest version.")
                    st.stop()

                # === PROCESS INPUT ===
                if audio_value is not None and audio_value != st.session_state.last_processed_audio:
                    with st.spinner("🎧 Analyzing your response..."):
                        st.session_state.last_processed_audio = audio_value
                        
                        # Read once so transcription and duration analysis use identical bytes.
                        audio_bytes = read_audio_bytes(audio_value)

                        # 1. Transcribe
                        user_text = interviewer.transcribe_audio(audio_bytes)
                        
                        if user_text.startswith("Error"):
                            st.error(user_text)
                            st.stop()
                        
                        # 2. Compute duration from the WAV header instead of a byte-size guess.
                        audio_duration_sec = wav_duration_seconds(audio_bytes)
                        if audio_duration_sec <= 0:
                            st.warning("Audio duration could not be read; pace scoring is omitted for this answer.")
                        
                        # 3. Speech analytics
                        speech_result = speech_analyzer.analyze(user_text, audio_duration_sec)
                        st.session_state.speech_metrics.append(speech_result)
                        
                        # 4. Camera metrics (if available)
                        camera_metrics = None
                        if st.session_state.camera_enabled and camera_feature_available:
                            try:
                                if 'ctx' in dir() and ctx and ctx.video_processor:
                                    camera_metrics = ctx.video_processor.get_session_summary()
                            except Exception:
                                camera_metrics = None
                        
                        # 5. Get AI Response with full context
                        resume_context = st.session_state.get('resume_text', '')[:1500]
                        
                        ai_response = interviewer.get_ai_response(
                            history=st.session_state.interview_history + [{"role": "user", "content": user_text}], 
                            target_role=job_context.get('title', 'AI Engineer'),
                            company_name=job_context.get('company', ''),
                            job_description=job_context.get('description', ''),
                            resume_context=resume_context,
                            interview_focus=config.get('focus', 'balanced'),
                            difficulty=config.get('difficulty', 'medium')
                        )
                        
                        # 6. Score the answer
                        llm_scores = ai_response.get('answer_score', {})
                        performance_score = interview_scorer.score_answer(
                            llm_scores=llm_scores,
                            speech_metrics=speech_result,
                            camera_metrics=camera_metrics
                        )
                        st.session_state.interview_scores.append(performance_score)
                        
                        # 7. Save user message with score attached
                        st.session_state.interview_history.append({
                            "role": "user", 
                            "content": user_text,
                            "score": performance_score
                        })
                        
                        # 8. Save assistant response
                        st.session_state.interview_history.append({
                            "role": "assistant", 
                            "content": ai_response['question'],
                            "sample_answer": ai_response['sample_answer']
                        })
                        
                        # 9. Generate audio
                        cleanup_old_audio()
                        new_path = interviewer.text_to_speech(ai_response['question'])
                        st.session_state.current_audio_path = new_path
                        
                        st.rerun()
                    
    # === TAB 6: MARKET INTELLIGENCE ===
    with tab6:
        st.header("Market intelligence", divider="violet")
        st.caption("Real-time skill demand analysis with historical trend tracking")
        
        snapshot = st.session_state.get('market_snapshot', {})
        historical = st.session_state.get('market_history', [])

        if snapshot.get('data_quality') == 'no_verified_jobs':
            st.warning(
                "Market intelligence is unavailable because no verified full job pages were retrieved. "
                "Synthetic demo jobs are intentionally excluded from these analytics."
            )
        
        if snapshot:
            # Summary metrics
            mi_col1, mi_col2, mi_col3, mi_col4 = st.columns(4)
            with mi_col1:
                st.metric("Jobs Analysed", snapshot.get('total_jobs', 0))
            with mi_col2:
                st.metric("Skills Detected", len(snapshot.get('skill_frequency', {})))
            with mi_col3:
                salary = snapshot.get('salary_signals', {})
                salary_currency = salary.get('currency', 'Unknown')
                if salary.get('mentions', 0) > 0:
                    st.metric(f"Median Salary ({salary_currency})", f"{salary['median']:,}")
                else:
                    st.metric(f"Median Salary ({salary_currency})", "No data")
            with mi_col4:
                st.metric("Snapshots Saved", len(historical))
            
            st.divider()
            
            # Skill Demand Ranking
            demand_ranking = snapshot.get('demand_ranking', [])
            if demand_ranking:
                st.plotly_chart(
                    plot_skill_demand_bar(demand_ranking, top_n=20),
                    use_container_width=True
                )
            
            # Two-column layout: Treemap + Salary
            mi_left, mi_right = st.columns(2)
            with mi_left:
                freq = snapshot.get('skill_frequency', {})
                if freq:
                    st.plotly_chart(
                        plot_skill_frequency_treemap(freq),
                        use_container_width=True
                    )
            with mi_right:
                salary_data = snapshot.get('salary_signals', {})
                st.plotly_chart(
                    plot_salary_distribution(salary_data),
                    use_container_width=True
                )
            
            st.divider()
            
            # Trend Analysis (requires ≥2 snapshots)
            if len(historical) >= 2:
                st.subheader("📈 Historical Trends")
                
                market_engine = MarketIntelligenceEngine(snapshots_dir=session_paths.market_snapshots)
                ts_df = market_engine.analyze_time_series(historical)
                
                if ts_df is not None:
                    st.plotly_chart(
                        plot_trend_lines(ts_df),
                        use_container_width=True
                    )
                
                # Technology growth
                prev_snapshot = historical[-2]
                current_freq = snapshot.get('skill_frequency', {})
                prev_freq = prev_snapshot.get('skill_frequency', {})
                trends = market_engine.detect_technology_trends(current_freq, prev_freq)
                
                if trends:
                    st.plotly_chart(
                        plot_technology_growth(trends),
                        use_container_width=True
                    )
            else:
                st.info("📊 Run analysis multiple times to unlock trend tracking. Each run saves a market snapshot.")
        else:
            st.info("Run analysis first to generate market intelligence data.")
    
    # === TAB 7: SKILL DEPENDENCY GRAPH ===
    with tab7:
        st.header("Skill dependency graph", divider="violet")
        st.caption("Knowledge-graph-style learning path with prerequisite chains and time estimates")
        
        dependency_chain = st.session_state.get('dependency_chain', {})
        
        if dependency_chain and dependency_chain.get('learning_path'):
            # Summary metrics
            sg_col1, sg_col2, sg_col3, sg_col4 = st.columns(4)
            with sg_col1:
                st.metric("Skills to Learn", len(dependency_chain['learning_path']))
            with sg_col2:
                st.metric("Total Hours", f"{dependency_chain['total_hours']}h")
            with sg_col3:
                st.metric("Estimated Time", f"{dependency_chain['total_months']} months")
            with sg_col4:
                priority_sum = dependency_chain.get('priority_summary', {})
                critical = priority_sum.get('Critical', 0)
                st.metric("Critical Skills", critical)
            
            st.divider()
            
            # Mermaid dependency graph
            mermaid_code = dependency_chain.get('mermaid_graph', '')
            if mermaid_code:
                st.subheader("📊 Dependency Visualisation")
                st.markdown(f"```mermaid\n{mermaid_code}\n```")
            
            st.divider()
            
            # Ordered learning path
            st.subheader("📋 Ordered Learning Path")
            st.markdown("*Skills are sorted so prerequisites come first. Learn them in this order.*")
            
            for i, node in enumerate(dependency_chain['learning_path'], 1):
                priority = node['priority']
                priority_icons = {"Critical": "🔴", "High": "🟡", "Medium": "🟢"}
                icon = priority_icons.get(priority, "⚪")
                
                with st.expander(
                    f"{icon} {i}. {node['skill']} — {node['estimated_hours']}h · {node['difficulty']} · {priority}",
                    expanded=(priority == "Critical")
                ):
                    sc1, sc2 = st.columns([2, 1])
                    with sc1:
                        st.markdown(f"**Category:** {node['category']}")
                        st.markdown(f"**Estimated Time:** {node['estimated_hours']} hours")
                        st.markdown(f"**Difficulty:** {node['difficulty']}")
                        
                        # Prerequisites status
                        if node['prerequisites_met']:
                            st.success(f"✅ Prerequisites met: {', '.join(node['prerequisites_met'])}")
                        if node['prerequisites_missing']:
                            st.warning(f"❌ Prerequisites missing: {', '.join(node['prerequisites_missing'])}")
                        if not node['prerequisites_all']:
                            st.info("No prerequisites — you can start immediately!")
                    
                    with sc2:
                        if node.get('severity_score', 0) > 0:
                            st.metric("Gap Severity", f"{node['severity_score']:.1f}")
                        st.metric("Priority Score", f"{node.get('priority_score', 0):.1f}")
        else:
            st.info("Run analysis first to generate the skill dependency graph.")
    
    # === TAB 8: RESUME LAB ===
    with tab8:
        st.header("Resume lab", divider="violet")
        st.caption("Track and compare multiple resume versions — A/B experimentation for your career")
        
        optimizer = ResumeVersionOptimizer(storage_path=session_paths.resume_versions)
        versions = optimizer.get_version_history()
        
        if versions:
            # Best version badge
            best = optimizer.get_best_version()
            if best:
                st.success(f"🏆 **Best Performing Version:** {best['label']} — Avg Match: {best['scores']['avg_match']:.1%}")
            
            st.divider()
            
            # Score trend chart
            trend_data = optimizer.get_score_trend()
            if len(trend_data) >= 2:
                st.subheader("📈 Match Score Trend Across Versions")
                import plotly.graph_objects as go
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=[t['label'] for t in trend_data],
                    y=[t['avg_match'] * 100 for t in trend_data],
                    mode='lines+markers+text',
                    text=[f"{t['avg_match']:.0%}" for t in trend_data],
                    textposition='top center',
                    line=dict(color='#6366f1', width=3),
                    marker=dict(size=10),
                ))
                fig.update_layout(
                    yaxis_title="Avg Match Score (%)",
                    template="plotly_dark",
                    height=300,
                    margin=dict(t=20, b=40),
                )
                st.plotly_chart(fig, use_container_width=True)
            
            st.divider()
            
            # Version history table
            st.subheader("📋 Version History")
            version_data = []
            for v in reversed(versions):
                scores = v.get('scores', {})
                is_best = best and v['version_id'] == best['version_id']
                version_data.append({
                    "🏆": "🏆" if is_best else "",
                    "Version": v['label'],
                    "Date": v['timestamp'][:16].replace('T', ' '),
                    "Skills": v.get('skill_count', 0),
                    "Avg Match": f"{scores.get('avg_match', 0):.0%}",
                    "Excellent": scores.get('excellent_count', 0),
                    "Strong": scores.get('strong_count', 0),
                    "Jobs": scores.get('total_jobs', 0),
                })
            
            st.dataframe(pd.DataFrame(version_data), use_container_width=True, hide_index=True)
            
            st.divider()
            
            # A/B Comparison
            if len(versions) >= 2:
                st.subheader("🔬 A/B Version Comparison")
                
                version_labels = {v['label']: v['version_id'] for v in versions}
                ab_col1, ab_col2 = st.columns(2)
                
                with ab_col1:
                    label_a = st.selectbox("Version A:", list(version_labels.keys()), index=0)
                with ab_col2:
                    default_b = min(1, len(version_labels) - 1)
                    label_b = st.selectbox("Version B:", list(version_labels.keys()), index=default_b)
                
                if label_a != label_b:
                    comparison = optimizer.compare_versions(
                        version_labels[label_a], version_labels[label_b]
                    )
                    
                    if 'error' not in comparison:
                        deltas = comparison['deltas']
                        
                        cmp_col1, cmp_col2, cmp_col3 = st.columns(3)
                        with cmp_col1:
                            delta_val = deltas['avg_match']
                            st.metric(
                                "Avg Match Δ",
                                f"{comparison['version_b']['scores']['avg_match']:.1%}",
                                delta=f"{delta_val:+.1%}"
                            )
                        with cmp_col2:
                            st.metric(
                                "Excellent Matches Δ",
                                comparison['version_b']['scores']['excellent_count'],
                                delta=deltas['excellent_count']
                            )
                        with cmp_col3:
                            st.metric(
                                "Skills Δ",
                                comparison['version_b'].get('skill_count', 0),
                                delta=deltas['skill_count']
                            )
                        
                        # Winner announcement
                        imp = comparison.get('improvement_pct', 0)
                        if imp > 0:
                            st.success(f"📈 **{label_b}** outperforms {label_a} by **{imp:.1f}%**")
                        elif imp < 0:
                            st.warning(f"📉 **{label_a}** outperforms {label_b} by **{abs(imp):.1f}%**")
                        else:
                            st.info("🤝 Both versions perform equally.")
                else:
                    st.warning("Please select two different versions to compare.")
        else:
            st.info("No resume versions recorded yet. Run an analysis to create your first version!")

elif not uploaded_file:
    pass
