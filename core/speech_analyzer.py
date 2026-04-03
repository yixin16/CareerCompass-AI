"""
Speech Analytics Engine
Analyzes transcribed speech text for quantitative interview metrics.
Pure Python — no external dependencies beyond stdlib.
"""

import re
from collections import Counter
from typing import Dict, List, Tuple


class SpeechAnalyzer:
    """Extracts quantitative speech metrics from transcribed interview answers."""

    # Filler words / verbal crutches
    FILLER_PATTERNS: List[str] = [
        r"\bum\b", r"\buh\b", r"\bumm\b", r"\buhh\b",
        r"\blike\b",  # contextual, but flagged
        r"\byou know\b", r"\bbasically\b", r"\bactually\b",
        r"\bsort of\b", r"\bkind of\b", r"\bi mean\b",
        r"\bso yeah\b", r"\bright\b", r"\bokay so\b",
        r"\bliterally\b", r"\bhonestly\b",
    ]

    # Hedging / low-confidence phrases
    HEDGE_PATTERNS: List[str] = [
        r"\bi think\b", r"\bi guess\b", r"\bmaybe\b",
        r"\bprobably\b", r"\bnot sure\b", r"\bnot really sure\b",
        r"\bperhaps\b", r"\bsomewhat\b", r"\bkind of\b",
        r"\bi believe\b", r"\bit seems\b", r"\bmight be\b",
        r"\bcould be\b", r"\bi suppose\b",
    ]

    # Assertive / high-confidence phrases
    ASSERTIVE_PATTERNS: List[str] = [
        r"\bi built\b", r"\bi designed\b", r"\bi led\b",
        r"\bi implemented\b", r"\bi created\b", r"\bi developed\b",
        r"\bi achieved\b", r"\bi delivered\b", r"\bi managed\b",
        r"\bi optimized\b", r"\bi reduced\b", r"\bi increased\b",
        r"\bresulted in\b", r"\bi drove\b", r"\bi established\b",
        r"\bi architected\b", r"\bi spearheaded\b",
        r"\bsuccessfully\b", r"\bsignificantly\b",
    ]

    # STAR method indicator keywords
    STAR_KEYWORDS: Dict[str, List[str]] = {
        "situation": [
            r"\bthe situation was\b", r"\bwe were facing\b",
            r"\bthe challenge was\b", r"\bthe context was\b",
            r"\bat that time\b", r"\bthe problem was\b",
            r"\bin my previous role\b", r"\bwhen i was\b",
        ],
        "task": [
            r"\bmy task was\b", r"\bi was responsible\b",
            r"\bmy role was\b", r"\bi was tasked\b",
            r"\bthe goal was\b", r"\bi needed to\b",
            r"\bmy objective\b",
        ],
        "action": [
            r"\bi decided to\b", r"\bi took\b",
            r"\bthe approach i\b", r"\bwhat i did\b",
            r"\bi started by\b", r"\bi then\b",
            r"\bfirst i\b", r"\bmy approach was\b",
            r"\bi implemented\b", r"\bi designed\b",
        ],
        "result": [
            r"\bas a result\b", r"\bthe outcome was\b",
            r"\bthis led to\b", r"\bwe achieved\b",
            r"\bthe impact was\b", r"\bthis resulted in\b",
            r"\bultimately\b", r"\bin the end\b",
            r"\bwhich improved\b", r"\bwhich reduced\b",
        ],
    }

    def analyze(self, transcript: str, audio_duration_sec: float = 0.0) -> Dict:
        """
        Analyze a transcribed speech segment for interview quality metrics.

        Args:
            transcript: The transcribed text from the user's spoken answer.
            audio_duration_sec: Duration of the audio in seconds (for WPM calc).
                                If 0, WPM is estimated from word count.

        Returns:
            Dictionary containing all speech metrics and an overall score.
        """
        if not transcript or not transcript.strip():
            return self._empty_result()

        text_lower = transcript.lower().strip()
        words = self._tokenize(transcript)
        word_count = len(words)
        sentences = self._split_sentences(transcript)
        sentence_count = max(len(sentences), 1)

        # --- Core Metrics ---
        wpm = self._calc_wpm(word_count, audio_duration_sec)
        fillers = self._count_pattern_matches(text_lower, self.FILLER_PATTERNS)
        filler_count = sum(fillers.values())
        filler_ratio = filler_count / max(word_count, 1)

        hedges = self._count_pattern_matches(text_lower, self.HEDGE_PATTERNS)
        hedge_count = sum(hedges.values())

        assertives = self._count_pattern_matches(text_lower, self.ASSERTIVE_PATTERNS)
        assertive_count = sum(assertives.values())

        avg_sentence_length = word_count / sentence_count

        # Vocabulary diversity (type-token ratio)
        unique_words = set(w.lower() for w in words if len(w) > 2)
        vocab_diversity = len(unique_words) / max(word_count, 1)

        # STAR method detection
        star_components = self._detect_star_structure(text_lower)
        star_score = sum(1 for v in star_components.values() if v)
        star_detected = star_score >= 2  # At least 2 of 4 components

        # Pause indicators (repeated words, trailing fragments)
        pause_count = len(re.findall(r"\.{2,}|—|…", transcript))

        # --- Scoring ---
        wpm_score = self._score_wpm(wpm)
        filler_score = self._score_filler_ratio(filler_ratio)
        confidence_score = self._score_confidence(hedge_count, assertive_count, word_count)
        structure_score = self._score_structure(star_score, avg_sentence_length)
        vocabulary_score = self._score_vocabulary(vocab_diversity, word_count)

        overall_speech_score = int(
            wpm_score * 0.20
            + filler_score * 0.25
            + confidence_score * 0.25
            + structure_score * 0.15
            + vocabulary_score * 0.15
        )

        # Determine most common filler
        most_common_filler = ""
        if fillers:
            most_common_filler = max(fillers, key=fillers.get)

        return {
            # Raw metrics
            "word_count": word_count,
            "sentence_count": sentence_count,
            "words_per_minute": round(wpm, 1),
            "filler_word_count": filler_count,
            "filler_ratio": round(filler_ratio, 3),
            "filler_details": fillers,
            "most_common_filler": most_common_filler,
            "pause_indicators": pause_count,
            "avg_sentence_length": round(avg_sentence_length, 1),
            "vocabulary_diversity": round(vocab_diversity, 3),
            "hedge_count": hedge_count,
            "assertive_count": assertive_count,
            "confidence_indicators": hedge_count,
            "assertive_indicators": assertive_count,
            "star_structure_detected": star_detected,
            "star_components": star_components,

            # Component scores (0-100)
            "wpm_score": int(wpm_score),
            "filler_score": int(filler_score),
            "confidence_score": int(confidence_score),
            "structure_score": int(structure_score),
            "vocabulary_score": int(vocabulary_score),

            # Composite
            "overall_speech_score": max(0, min(100, overall_speech_score)),
        }

    # ─── Private Helpers ───────────────────────────────────────

    def _empty_result(self) -> Dict:
        """Return zeroed-out metrics for empty input."""
        return {
            "word_count": 0, "sentence_count": 0,
            "words_per_minute": 0.0, "filler_word_count": 0,
            "filler_ratio": 0.0, "filler_details": {},
            "most_common_filler": "", "pause_indicators": 0,
            "avg_sentence_length": 0.0, "vocabulary_diversity": 0.0,
            "hedge_count": 0, "assertive_count": 0,
            "confidence_indicators": 0, "assertive_indicators": 0,
            "star_structure_detected": False,
            "star_components": {"situation": False, "task": False, "action": False, "result": False},
            "wpm_score": 0, "filler_score": 0, "confidence_score": 0,
            "structure_score": 0, "vocabulary_score": 0,
            "overall_speech_score": 0,
        }

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Split text into word tokens."""
        return re.findall(r"\b[a-zA-Z']+\b", text)

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    @staticmethod
    def _calc_wpm(word_count: int, duration_sec: float) -> float:
        """Calculate words per minute."""
        if duration_sec > 0:
            return word_count / (duration_sec / 60.0)
        # Estimate: average speaking rate is ~150 WPM
        # If no duration, return word count as-is (can't compute WPM)
        return 0.0

    @staticmethod
    def _count_pattern_matches(text: str, patterns: List[str]) -> Dict[str, int]:
        """Count occurrences of each regex pattern in text."""
        counts = {}
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                # Clean pattern for display
                clean_name = pattern.replace(r"\b", "").strip()
                counts[clean_name] = len(matches)
        return counts

    def _detect_star_structure(self, text: str) -> Dict[str, bool]:
        """Check which STAR components are present."""
        result = {}
        for component, patterns in self.STAR_KEYWORDS.items():
            found = any(re.search(p, text, re.IGNORECASE) for p in patterns)
            result[component] = found
        return result

    # ─── Scoring Functions (0-100) ─────────────────────────────

    @staticmethod
    def _score_wpm(wpm: float) -> float:
        """Score: ideal WPM is 130-170. Penalize extremes."""
        if wpm <= 0:
            return 50.0  # Unknown, neutral score
        if 130 <= wpm <= 170:
            return 100.0
        elif 100 <= wpm < 130 or 170 < wpm <= 200:
            return 75.0
        elif 80 <= wpm < 100 or 200 < wpm <= 230:
            return 50.0
        else:
            return 25.0

    @staticmethod
    def _score_filler_ratio(ratio: float) -> float:
        """Score: lower filler ratio = higher score."""
        if ratio <= 0.01:
            return 100.0
        elif ratio <= 0.03:
            return 85.0
        elif ratio <= 0.05:
            return 70.0
        elif ratio <= 0.08:
            return 50.0
        elif ratio <= 0.12:
            return 30.0
        else:
            return 15.0

    @staticmethod
    def _score_confidence(hedge_count: int, assertive_count: int, word_count: int) -> float:
        """Score: assertive > hedging = confident."""
        if word_count < 10:
            return 50.0  # Too short to evaluate

        # Normalize per 100 words
        hedge_rate = (hedge_count / max(word_count, 1)) * 100
        assertive_rate = (assertive_count / max(word_count, 1)) * 100

        # Net confidence
        net = assertive_rate - hedge_rate

        if net >= 3.0:
            return 95.0
        elif net >= 1.5:
            return 80.0
        elif net >= 0:
            return 65.0
        elif net >= -1.5:
            return 45.0
        else:
            return 25.0

    @staticmethod
    def _score_structure(star_count: int, avg_sentence_length: float) -> float:
        """Score: STAR structure + reasonable sentence length."""
        score = 0.0

        # STAR components (0-4 found)
        score += star_count * 15  # 0-60 points from STAR

        # Sentence length (ideal: 12-25 words)
        if 12 <= avg_sentence_length <= 25:
            score += 40
        elif 8 <= avg_sentence_length < 12 or 25 < avg_sentence_length <= 35:
            score += 25
        else:
            score += 10

        return min(100.0, score)

    @staticmethod
    def _score_vocabulary(diversity: float, word_count: int) -> float:
        """Score: higher type-token ratio = richer vocabulary."""
        if word_count < 15:
            return 50.0  # Too short to judge

        # TTR typically decreases with longer texts, so adjust
        if diversity >= 0.65:
            return 95.0
        elif diversity >= 0.55:
            return 80.0
        elif diversity >= 0.45:
            return 65.0
        elif diversity >= 0.35:
            return 50.0
        else:
            return 30.0
