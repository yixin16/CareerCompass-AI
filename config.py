"""
Configuration Settings
Global settings for file paths, scanning parameters, and matching weights
"""

import os
from pathlib import Path

# ==========================================
# FILE PATHS
# ==========================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RESUME_DIR = BASE_DIR / "sample_data" / "resumes"
OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR = BASE_DIR / "logs"
RUNTIME_DIR = BASE_DIR / "runtime"
TEMP_UPLOADS_DIR = RUNTIME_DIR / "temp_uploads"
AUDIO_DIR = RUNTIME_DIR / "audio"
SESSIONS_DIR = RUNTIME_DIR / "sessions"

# Market Intelligence
MARKET_SNAPSHOTS_DIR = BASE_DIR / "data" / "market_snapshots"

# Resume Version Optimizer
RESUME_VERSIONS_FILE = DATA_DIR / "resume_versions.json"
MAX_RESUME_VERSIONS = 20
MAX_HISTORICAL_SNAPSHOTS = 50

# Create directories if they don't exist
for directory in [
    DATA_DIR,
    RESUME_DIR,
    OUTPUT_DIR,
    LOG_DIR,
    RUNTIME_DIR,
    TEMP_UPLOADS_DIR,
    AUDIO_DIR,
    SESSIONS_DIR,
    MARKET_SNAPSHOTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# ==========================================
# JOB SEARCH SETTINGS
# ==========================================
# Keywords to search for (customizable)
JOB_SEARCH_KEYWORDS = [
    "Data Scientist",
    "Machine Learning Engineer", 
    "Python Developer",
    "AI Engineer"
]

# Location for job search
JOB_SEARCH_LOCATION = "Malaysia"

# Maximum jobs to fetch total
TOTAL_MAX_JOBS = 30

# Enable synthetic jobs if scraper results are low
INCLUDE_SYNTHETIC_JOBS = True

# User Agent for scraping to avoid blocking
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# Local-first semantic model policy. Set CAREERCOMPASS_ALLOW_MODEL_DOWNLOAD=1
# explicitly when the first run is allowed to download model artifacts.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
ALLOW_EMBEDDING_MODEL_DOWNLOAD = (
    os.getenv("CAREERCOMPASS_ALLOW_MODEL_DOWNLOAD", "0").strip().lower()
    in {"1", "true", "yes", "on"}
)

# ==========================================
# MATCHING & SCORING
# ==========================================
# Weights for the overall match score
MATCHING_WEIGHTS = {
    'skills': 0.60,      # 60% weight on skill coverage
    'title': 0.20,       # 20% weight on semantic title alignment
    'experience': 0.20,  # 20% weight on experience requirements
}

# Weights for different skill categories in resume analysis
SKILL_CATEGORY_WEIGHTS = {
    'languages': 1.0,
    'ml_ai': 1.2,        # High value skills
    'data_engineering': 1.1,
    'cloud': 1.1,
    'web_frameworks': 0.9,
    'databases': 1.0,
    'tools': 0.8
}

# Thresholds for match quality classification
MATCH_THRESHOLDS = {
    'excellent': 0.85,
    'strong': 0.70,
    'good': 0.55,
    'fair': 0.40
}

# ==========================================
# LEARNING RESOURCES
# ==========================================
LEARNING_PLATFORMS = {
    'coursera': 'https://www.coursera.org/search?query=',
    'udemy': 'https://www.udemy.com/courses/search/?q=',
    'edx': 'https://www.edx.org/search?q=',
    'pluralsight': 'https://www.pluralsight.com/search?q=',
    'youtube': 'https://www.youtube.com/results?search_query=',
    'freecodecamp': 'https://www.freecodecamp.org/news/search/?query='
}

DOCUMENTATION_SITES = {
    'python': 'https://docs.python.org/3/',
    'pandas': 'https://pandas.pydata.org/docs/',
    'numpy': 'https://numpy.org/doc/',
    'scikit-learn': 'https://scikit-learn.org/stable/documentation.html',
    'tensorflow': 'https://www.tensorflow.org/learn',
    'pytorch': 'https://pytorch.org/docs/stable/index.html',
    'docker': 'https://docs.docker.com/',
    'kubernetes': 'https://kubernetes.io/docs/home/',
    'react': 'https://react.dev/',
    'django': 'https://docs.djangoproject.com/en/stable/'
}
