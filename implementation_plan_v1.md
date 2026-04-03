# Enhanced Mock Interview: Camera Monitoring + Performance Scoring + Speech Analytics

Enhance the existing CareerCompass AI Mock Interview (Tab 5) with three major features:
1. **Camera Monitoring** — Real-time face/body analysis via webcam using MediaPipe
2. **Performance Scoring Engine** — Quantitative rubric scoring each answer across multiple dimensions
3. **Speech Analytics** — Speaking speed, filler words, pause frequency, confidence tone analysis

All features integrate into the existing `core/interviewer.py` + `app.py` Tab 5 flow. No database required — everything runs in Streamlit session state.

---

## User Review Required

> [!IMPORTANT]
> **Webcam Access**: Camera monitoring uses `streamlit-webrtc` for browser-based webcam streaming + `mediapipe` for face/pose analysis. This requires the browser to grant camera permission. The feature will be **optional** — interview works without camera, but shows reduced analytics.

> [!WARNING]
> **New Dependencies** (~150MB total):
> - `mediapipe` (~40MB) — Google's face mesh + pose detection (cross-platform, no GPU required)
> - `streamlit-webrtc` (~5MB) — WebRTC integration for Streamlit webcam
> - `opencv-python-headless` (~40MB) — Image processing (headless = no GUI, smaller)
> - No heavy ML models needed — MediaPipe runs lightweight on CPU

> [!IMPORTANT]
> **LLM JSON Output Change**: The interviewer's JSON response will be **expanded** from `{question, sample_answer}` to include `{question, sample_answer, answer_score}` where `answer_score` contains per-dimension rubric scores. This uses the Groq API (same key, same model, slightly larger response).

---

## Proposed Changes

### Component 1: Speech Analytics Engine

Pure Python analysis of transcribed text — no additional AI calls needed. This runs on every user answer immediately after Whisper transcription.

#### [NEW] [core/speech_analyzer.py](file:///c:/Projects/CareerCompass%20AI%20Intelligent%20Resume%20&%20Market%20Gap%20Analyzer/core/speech_analyzer.py)

**Purpose**: Analyze transcribed speech text for quantitative metrics.

**Class `SpeechAnalyzer`**:

- `analyze(transcript: str, audio_duration_sec: float) -> dict`

**Metrics computed**:
| Metric | How | Output |
|--------|-----|--------|
| `words_per_minute` | `word_count / (duration / 60)` | float (ideal: 130-170 WPM) |
| `filler_word_count` | Regex match against filler list: "um", "uh", "like", "you know", "basically", "actually", "sort of", "kind of", "I mean" | int |
| `filler_ratio` | `filler_count / total_words` | float (lower is better) |
| `pause_indicators` | Count of `...`, long repeated words, or sentence fragments | int |
| `avg_sentence_length` | `total_words / sentence_count` | float |
| `vocabulary_diversity` | `unique_words / total_words` (type-token ratio) | float |
| `confidence_indicators` | Count of hedging phrases: "I think", "maybe", "probably", "not sure", "I guess" | int |
| `assertive_indicators` | Count of strong phrases: "I built", "I led", "I designed", "resulted in", "achieved" | int |
| `star_structure_detected` | Boolean check for situation/task/action/result keywords | bool |
| `overall_speech_score` | Weighted composite 0-100 | int |

**Scoring formula**:
```python
speech_score = (
    wpm_score * 0.20 +         # Penalize too fast (>200) or too slow (<100)
    filler_score * 0.25 +       # Lower filler ratio = higher score
    confidence_score * 0.25 +   # More assertive, less hedging = higher
    structure_score * 0.15 +    # STAR method detection bonus
    vocabulary_score * 0.15     # Vocabulary diversity
)
```

**Dependencies**: None (pure stdlib: `re`, `collections`)

---

### Component 2: Camera Monitor with MediaPipe

Browser webcam → frame capture → MediaPipe face mesh + pose → behavioral signals. Runs in a background WebRTC thread alongside the interview.

#### [NEW] [core/camera_analyzer.py](file:///c:/Projects/CareerCompass%20AI%20Intelligent%20Resume%20&%20Market%20Gap%20Analyzer/core/camera_analyzer.py)

**Purpose**: Process webcam frames to extract face and body behavioral signals.

**Class `CameraAnalyzer`**:

Uses `mediapipe.solutions.face_mesh` (468 face landmarks) and `mediapipe.solutions.pose` (33 body landmarks).

**Methods**:
- `__init__()` — initializes MediaPipe models (lazy singleton like `SemanticMatcher`)
- `analyze_frame(frame: np.ndarray) -> FrameAnalysis` — single frame analysis
- `get_session_summary() -> dict` — aggregated metrics over the full interview session

**FrameAnalysis output per frame**:
| Signal | How (MediaPipe landmarks) | Output |
|--------|---------------------------|--------|
| `eye_contact` | Iris landmarks (468-477): compute gaze vector, check if looking at camera center | bool |
| `head_pose` | Nose tip + chin + ear landmarks → Euler angles (pitch, yaw, roll) | str: "forward" / "left" / "right" / "down" |
| `facial_expression` | Lip corner distance ratio, brow raise distance, mouth openness → classify | str: "neutral" / "smiling" / "stressed" / "speaking" |
| `attention_drift` | If gaze is off-center for >2 consecutive seconds | bool |
| `posture_score` | Shoulder landmarks (11,12) alignment — are they level? | str: "good" / "slouching" / "leaning" |
| `movement_frequency` | Frame-to-frame shoulder/nose displacement magnitude | float (lower = more stable) |
| `fidget_detected` | Sudden high-frequency hand movement (wrist landmarks 15,16) | bool |

**Session aggregation** (stored in buffer, computed on `get_session_summary()`):
```python
{
    "eye_contact_pct": 78.5,          # % of frames with direct eye contact
    "avg_head_stability": 0.85,       # 0-1, higher = more stable
    "dominant_expression": "neutral",  # Most frequent expression
    "smile_frequency": 12.3,          # Smiles per minute
    "posture_score": 82,              # 0-100
    "fidget_count": 3,                # Total fidget events
    "attention_drift_count": 2,       # Times looked away >2s
    "movement_stability": 0.9,        # 0-1, higher = calmer
    "overall_body_language_score": 76  # Weighted composite 0-100
}
```

**Body language scoring formula**:
```python
body_score = (
    eye_contact_pct * 0.30 +        # Eye contact is king
    posture_normalized * 0.20 +      # Good posture matters
    stability_score * 0.15 +         # Don't fidget
    expression_score * 0.15 +        # Positive expressions
    attention_score * 0.20           # Stay focused
)
```

#### [NEW] [core/camera_stream.py](file:///c:/Projects/CareerCompass%20AI%20Intelligent%20Resume%20&%20Market%20Gap%20Analyzer/core/camera_stream.py)

**Purpose**: WebRTC video processor that bridges `streamlit-webrtc` to `CameraAnalyzer`.

**Class `InterviewVideoProcessor(VideoProcessorBase)`**:
- `recv(frame)` — called per webcam frame by streamlit-webrtc
- Calls `CameraAnalyzer.analyze_frame()` on each frame
- Draws real-time overlay on the video: small green/red dot for eye contact, posture indicator
- Stores analysis results in a thread-safe buffer for the main Streamlit thread to read
- Rate-limited to analyze every 3rd frame (performance: ~10 FPS analysis on CPU)

---

### Component 3: Performance Scoring Engine

The LLM already evaluates answers — this enhancement makes the evaluation **quantitative** with a structured rubric.

#### [NEW] [core/interview_scorer.py](file:///c:/Projects/CareerCompass%20AI%20Intelligent%20Resume%20&%20Market%20Gap%20Analyzer/core/interview_scorer.py)

**Purpose**: Combine LLM answer evaluation + speech analytics + camera analytics into a unified score.

**Class `InterviewScorer`**:

**Methods**:
- `score_answer(llm_scores: dict, speech_metrics: dict, camera_metrics: dict) -> PerformanceScore`
- `get_session_report(all_scores: list) -> SessionReport`

**Per-answer rubric (PerformanceScore)**:
```python
{
    # LLM-evaluated (from expanded JSON output)
    "content_relevance": 8,       # 1-10: Did they answer the question?
    "technical_depth": 7,         # 1-10: Depth of technical knowledge shown
    "communication_clarity": 8,   # 1-10: Was the answer clear and structured?
    "star_method_usage": 6,       # 1-10: STAR method adherence (behavioral Qs)
    "specific_examples": 7,       # 1-10: Did they give concrete examples?
    
    # Speech analytics (from SpeechAnalyzer)
    "speech_pace": 85,            # 0-100: WPM in ideal range
    "verbal_confidence": 72,      # 0-100: Assertive vs hedging ratio
    "filler_control": 90,         # 0-100: Low filler word usage
    
    # Camera analytics (from CameraAnalyzer, if available)
    "eye_contact": 78,            # 0-100
    "body_language": 76,          # 0-100
    "composure": 82,              # 0-100: Stability + expression
    
    # Composite
    "overall_score": 79,          # 0-100 weighted average
    "grade": "B+",                # A/B/C/D/F mapping
    "top_strength": "Strong technical examples with metrics",
    "improvement_area": "Reduce filler words and maintain eye contact"
}
```

**Overall score weighting**:
```python
overall = (
    content_score * 0.35 +      # What you say matters most
    speech_score * 0.25 +       # How you say it
    body_language_score * 0.20 + # How you look (if camera available)
    structure_score * 0.20      # STAR method, clarity
)
# If no camera: redistribute 0.20 → content gets 0.45, speech 0.30, structure 0.25
```

**Session report (`get_session_report`)**:
```python
{
    "total_questions": 8,
    "avg_overall_score": 76,
    "score_trend": [72, 74, 78, 80, 75, 79, 82, 68],  # Per-answer
    "grade": "B+",
    "dimension_averages": {
        "content": 78, "speech": 74, "body_language": 72, "structure": 80
    },
    "strengths": ["Strong technical depth", "Good use of STAR method"],
    "improvements": ["Reduce filler words", "More eye contact", "Speak more slowly"],
    "speech_summary": {
        "avg_wpm": 158,
        "total_fillers": 12,
        "most_common_filler": "like"
    },
    "body_language_summary": {
        "eye_contact_pct": 73,
        "posture_avg": 81,
        "fidget_events": 5
    }
}
```

---

### Component 4: Enhanced LLM Prompt (Interviewer Expansion)

#### [MODIFY] [interviewer.py](file:///c:/Projects/CareerCompass%20AI%20Intelligent%20Resume%20&%20Market%20Gap%20Analyzer/core/interviewer.py)

**Changes**:
1. **Expand JSON output format** — add `answer_score` to the response schema:
```json
{
    "question": "...",
    "sample_answer": "...",
    "answer_score": {
        "content_relevance": 8,
        "technical_depth": 7,
        "communication_clarity": 8,
        "star_method_usage": 6,
        "specific_examples": 7,
        "feedback_summary": "Strong answer with specific examples. Could improve..."
    }
}
```
2. **Add scoring instructions** to the system prompt — rubric definition with clear 1-10 scale descriptions
3. **Add `score_initial_greeting` method** — returns zeroed scores for round 1 (no answer to score yet)
4. **Increase `max_tokens`** from 1200 → 1500 to accommodate the scoring output
5. **Backward compatible** — if `answer_score` missing from response, gracefully default to empty scores

---

### Component 5: Enhanced Streamlit UI (Tab 5)

#### [MODIFY] [app.py](file:///c:/Projects/CareerCompass%20AI%20Intelligent%20Resume%20&%20Market%20Gap%20Analyzer/app.py)

**Changes to the Mock Interview tab (Tab 5, lines 621-1019)**:

##### A. Configuration Scene (pre-interview) additions:
- Add toggle: "📸 Enable Camera Monitoring" (default: off)  
- Add info box explaining what camera monitors

##### B. Active Interview Scene — layout restructure:

**Current layout**: Single column chat
**New layout**: Two-column with live analytics sidebar

```
┌──────────────────────────┬─────────────────────┐
│                          │  📸 Camera Feed      │
│   Chat History           │  ┌─────────────┐    │
│   (questions/answers)    │  │  Webcam      │    │
│                          │  │  w/ overlay  │    │
│                          │  └─────────────┘    │
│                          │                     │
│                          │  📊 Live Metrics     │
│                          │  Eye Contact: 78%   │
│                          │  Posture: ✅ Good    │
│                          │  Pace: 145 WPM      │
│                          │  Fillers: 2          │
├──────────────────────────┤                     │
│  🎙️ Record your answer   │  📈 Score Trend      │
│  [▶️ Record]              │  [sparkline chart]  │
└──────────────────────────┴─────────────────────┘
```

##### C. Per-answer scoring display:
After each answer is processed, show an expandable score card:
```
📊 Answer Score: 79/100 (B+)
├── Content Relevance:     ████████░░ 8/10
├── Technical Depth:       ███████░░░ 7/10  
├── Communication:         ████████░░ 8/10
├── Speech Pace:           █████████░ 145 WPM ✅
├── Filler Control:        ████████░░ 2 fillers
├── Eye Contact:           ████████░░ 78%
└── Body Language:         ████████░░ 76/100
💪 Strength: Strong technical examples with metrics
📌 Improve: Reduce filler words, maintain eye contact
```

##### D. Session summary (on Exit):
When user clicks "Exit", show a full session report with:
- Overall grade and score
- Score trend chart (plotly line chart)
- Dimension radar chart
- Top 3 strengths / Top 3 improvements
- Speech analytics summary
- Body language summary (if camera was on)
- Download button for report (markdown)

##### E. Audio duration tracking:
- Track `audio_value` byte length to estimate duration for WPM calculation
- Pass duration to `SpeechAnalyzer`

---

### Component 6: Session State Additions

New session state keys (no database):
```python
st.session_state['interview_scores'] = []        # List of PerformanceScore dicts
st.session_state['speech_metrics'] = []           # List of SpeechAnalyzer results
st.session_state['camera_enabled'] = False        # Camera toggle
st.session_state['camera_analyzer'] = None        # CameraAnalyzer instance
st.session_state['camera_session_data'] = {}      # Aggregated camera metrics
```

---

## File Summary

| File | Type | Purpose | Size Est. |
|------|------|---------|-----------|
| `core/speech_analyzer.py` | NEW | Text-based speech metrics (pure Python) | ~180 lines |
| `core/camera_analyzer.py` | NEW | MediaPipe face/body analysis | ~280 lines |
| `core/camera_stream.py` | NEW | WebRTC video processor bridge | ~120 lines |
| `core/interview_scorer.py` | NEW | Unified scoring engine + session reports | ~250 lines |
| `core/interviewer.py` | MODIFY | Expanded JSON output with rubric scores | ~50 lines changed |
| `app.py` | MODIFY | Tab 5 UI: camera, scores, summary | ~200 lines changed |
| `requirements.txt` | MODIFY | Add 3 new dependencies | +3 lines |

---

## Implementation Order

1. `core/speech_analyzer.py` — zero dependencies, immediately testable
2. `core/interview_scorer.py` — scoring engine (uses speech analyzer output)
3. `core/interviewer.py` — expand LLM prompt for rubric scoring
4. `core/camera_analyzer.py` — MediaPipe frame analysis
5. `core/camera_stream.py` — WebRTC bridge
6. `app.py` — integrate all into Tab 5 UI
7. `requirements.txt` — add dependencies

---

## Open Questions

> [!IMPORTANT]
> **Camera dependency weight**: `mediapipe` + `opencv-python-headless` adds ~80MB. The camera feature is **fully optional** (works without it). Should I make these optional imports with graceful fallback, or require them?

---

## Verification Plan

### Automated
- Test `SpeechAnalyzer` with sample transcripts (fast/slow speech, many/few fillers)
- Test `InterviewScorer` with mock data for all scoring paths
- Test camera-disabled path (scores without body language)

### Manual
- Run full interview session with camera on → verify live overlay and metrics
- Run interview without camera → verify scores still work (speech + content only)
- Check Exit session report renders correctly with charts
- Verify LLM still returns valid JSON with the expanded schema
