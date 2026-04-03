"""
Interview Performance Scoring Engine
Combines LLM answer evaluation, speech analytics, and camera analytics
into a unified quantitative score with session-level reporting.
"""

from typing import Dict, List, Optional


class InterviewScorer:
    """
    Aggregates scores from three analytical dimensions:
    1. Content quality (LLM-evaluated rubric)
    2. Speech delivery (SpeechAnalyzer metrics)
    3. Body language (CameraAnalyzer metrics, optional)

    All scores are on a 0-100 scale. Letter grades: A/B/C/D/F.
    """

    # Weights when camera IS available
    WEIGHTS_WITH_CAMERA = {
        "content": 0.35,
        "speech": 0.25,
        "body_language": 0.20,
        "structure": 0.20,
    }

    # Weights when camera is NOT available (redistribute body_language)
    WEIGHTS_WITHOUT_CAMERA = {
        "content": 0.45,
        "speech": 0.30,
        "structure": 0.25,
    }

    # Grade boundaries
    GRADE_MAP = [
        (93, "A"),  (90, "A-"),
        (87, "B+"), (83, "B"),  (80, "B-"),
        (77, "C+"), (73, "C"),  (70, "C-"),
        (67, "D+"), (63, "D"),  (60, "D-"),
        (0,  "F"),
    ]

    def score_answer(
        self,
        llm_scores: Optional[Dict] = None,
        speech_metrics: Optional[Dict] = None,
        camera_metrics: Optional[Dict] = None,
    ) -> Dict:
        """
        Score a single interview answer across all dimensions.

        Args:
            llm_scores: From expanded LLM JSON output (answer_score block).
                        Keys: content_relevance, technical_depth, communication_clarity,
                              star_method_usage, specific_examples (each 1-10)
            speech_metrics: From SpeechAnalyzer.analyze()
            camera_metrics: From CameraAnalyzer (optional, can be None)

        Returns:
            PerformanceScore dictionary with per-dimension + composite scores.
        """
        llm_scores = llm_scores or {}
        speech_metrics = speech_metrics or {}
        has_camera = camera_metrics is not None and bool(camera_metrics)

        # --- Dimension 1: Content (from LLM, 1-10 → 0-100) ---
        content_relevance = self._scale_10_to_100(llm_scores.get("content_relevance", 5))
        technical_depth = self._scale_10_to_100(llm_scores.get("technical_depth", 5))
        communication_clarity = self._scale_10_to_100(llm_scores.get("communication_clarity", 5))
        specific_examples = self._scale_10_to_100(llm_scores.get("specific_examples", 5))

        content_score = (
            content_relevance * 0.30
            + technical_depth * 0.30
            + communication_clarity * 0.25
            + specific_examples * 0.15
        )

        # --- Dimension 2: Structure (from LLM + speech) ---
        star_usage = self._scale_10_to_100(llm_scores.get("star_method_usage", 5))
        speech_structure = speech_metrics.get("structure_score", 50)
        structure_score = star_usage * 0.50 + speech_structure * 0.50

        # --- Dimension 3: Speech delivery ---
        speech_pace = speech_metrics.get("wpm_score", 50)
        verbal_confidence = speech_metrics.get("confidence_score", 50)
        filler_control = speech_metrics.get("filler_score", 50)
        vocabulary = speech_metrics.get("vocabulary_score", 50)

        speech_score = (
            speech_pace * 0.25
            + verbal_confidence * 0.30
            + filler_control * 0.30
            + vocabulary * 0.15
        )

        # --- Dimension 4: Body language (optional) ---
        body_language_score = 0
        eye_contact_score = 0
        composure_score = 0
        if has_camera:
            eye_contact_score = camera_metrics.get("eye_contact_pct", 50)
            posture = camera_metrics.get("posture_score", 50)
            stability = camera_metrics.get("movement_stability", 0.5) * 100
            attention = max(0, 100 - camera_metrics.get("attention_drift_count", 0) * 15)

            body_language_score = (
                eye_contact_score * 0.30
                + posture * 0.20
                + stability * 0.15
                + attention * 0.20
                + camera_metrics.get("overall_body_language_score", 50) * 0.15
            )
            composure_score = (stability * 0.5 + posture * 0.3 + attention * 0.2)

        # --- Composite Score ---
        if has_camera:
            weights = self.WEIGHTS_WITH_CAMERA
            overall = (
                content_score * weights["content"]
                + speech_score * weights["speech"]
                + body_language_score * weights["body_language"]
                + structure_score * weights["structure"]
            )
        else:
            weights = self.WEIGHTS_WITHOUT_CAMERA
            overall = (
                content_score * weights["content"]
                + speech_score * weights["speech"]
                + structure_score * weights["structure"]
            )

        overall = max(0, min(100, int(overall)))
        grade = self._get_grade(overall)

        # --- Strength / Improvement identification ---
        dimensions = {
            "Content relevance": content_relevance,
            "Technical depth": technical_depth,
            "Communication clarity": communication_clarity,
            "Specific examples": specific_examples,
            "Speech pace": speech_pace,
            "Verbal confidence": verbal_confidence,
            "Filler word control": filler_control,
            "STAR method usage": star_usage,
        }
        if has_camera:
            dimensions["Eye contact"] = eye_contact_score
            dimensions["Body language"] = body_language_score

        sorted_dims = sorted(dimensions.items(), key=lambda x: x[1], reverse=True)
        top_strength = sorted_dims[0][0] if sorted_dims else "N/A"
        improvement_area = sorted_dims[-1][0] if sorted_dims else "N/A"

        # Feedback summary from LLM
        feedback = llm_scores.get("feedback_summary", "")

        return {
            # LLM-evaluated
            "content_relevance": int(content_relevance),
            "technical_depth": int(technical_depth),
            "communication_clarity": int(communication_clarity),
            "star_method_usage": int(star_usage),
            "specific_examples": int(specific_examples),

            # Speech analytics
            "speech_pace": int(speech_pace),
            "verbal_confidence": int(verbal_confidence),
            "filler_control": int(filler_control),

            # Camera analytics
            "eye_contact": int(eye_contact_score) if has_camera else None,
            "body_language": int(body_language_score) if has_camera else None,
            "composure": int(composure_score) if has_camera else None,

            # Dimension composites
            "content_score": int(content_score),
            "speech_score": int(speech_score),
            "body_language_score": int(body_language_score) if has_camera else None,
            "structure_score": int(structure_score),

            # Overall
            "overall_score": overall,
            "grade": grade,
            "has_camera": has_camera,
            "top_strength": top_strength,
            "improvement_area": improvement_area,
            "feedback_summary": feedback,

            # Raw data pass-through for UI
            "words_per_minute": speech_metrics.get("words_per_minute", 0),
            "filler_word_count": speech_metrics.get("filler_word_count", 0),
            "most_common_filler": speech_metrics.get("most_common_filler", ""),
            "star_detected": speech_metrics.get("star_structure_detected", False),
        }

    def get_session_report(self, all_scores: List[Dict]) -> Dict:
        """
        Generate an aggregate session report from all per-answer scores.

        Args:
            all_scores: List of PerformanceScore dicts from score_answer().

        Returns:
            SessionReport with averages, trends, strengths, improvements.
        """
        if not all_scores:
            return self._empty_session_report()

        total_questions = len(all_scores)

        # Score trend
        score_trend = [s.get("overall_score", 0) for s in all_scores]
        avg_overall = sum(score_trend) / len(score_trend)

        # Dimension averages
        def _avg(key: str) -> int:
            vals = [s.get(key, 0) for s in all_scores if s.get(key) is not None]
            return int(sum(vals) / len(vals)) if vals else 0

        dimension_avgs = {
            "content": _avg("content_score"),
            "speech": _avg("speech_score"),
            "structure": _avg("structure_score"),
        }

        # Camera data (only if any answer had camera)
        has_any_camera = any(s.get("has_camera", False) for s in all_scores)
        if has_any_camera:
            dimension_avgs["body_language"] = _avg("body_language_score")

        # Grade
        grade = self._get_grade(int(avg_overall))

        # Identify strengths and improvements across all dimensions
        all_dims = {}
        for key in ["content_relevance", "technical_depth", "communication_clarity",
                     "specific_examples", "speech_pace", "verbal_confidence",
                     "filler_control", "star_method_usage"]:
            all_dims[key] = _avg(key)

        if has_any_camera:
            all_dims["eye_contact"] = _avg("eye_contact")
            all_dims["body_language"] = _avg("body_language")

        sorted_dims = sorted(all_dims.items(), key=lambda x: x[1], reverse=True)

        strengths = [
            self._dim_to_human(k) for k, v in sorted_dims[:3] if v >= 60
        ]
        improvements = [
            self._dim_to_human(k) for k, v in sorted_dims[-3:] if v < 80
        ]

        # Speech summary
        total_fillers = sum(s.get("filler_word_count", 0) for s in all_scores)
        avg_wpm_vals = [s.get("words_per_minute", 0) for s in all_scores if s.get("words_per_minute", 0) > 0]
        avg_wpm = int(sum(avg_wpm_vals) / len(avg_wpm_vals)) if avg_wpm_vals else 0

        # Most common filler across session
        filler_counts = {}
        for s in all_scores:
            filler = s.get("most_common_filler", "")
            if filler:
                filler_counts[filler] = filler_counts.get(filler, 0) + 1
        most_common_filler = max(filler_counts, key=filler_counts.get) if filler_counts else ""

        speech_summary = {
            "avg_wpm": avg_wpm,
            "total_fillers": total_fillers,
            "most_common_filler": most_common_filler,
        }

        # Body language summary
        body_language_summary = {}
        if has_any_camera:
            body_language_summary = {
                "eye_contact_pct": _avg("eye_contact"),
                "posture_avg": _avg("body_language"),
                "composure_avg": _avg("composure"),
            }

        # Improvement trajectory
        improving = False
        if len(score_trend) >= 3:
            first_half = sum(score_trend[:len(score_trend)//2]) / max(len(score_trend)//2, 1)
            second_half = sum(score_trend[len(score_trend)//2:]) / max(len(score_trend) - len(score_trend)//2, 1)
            improving = second_half > first_half

        return {
            "total_questions": total_questions,
            "avg_overall_score": int(avg_overall),
            "score_trend": score_trend,
            "grade": grade,
            "improving": improving,
            "dimension_averages": dimension_avgs,
            "strengths": strengths or ["Keep practicing to build strengths"],
            "improvements": improvements or ["Great performance across all areas"],
            "speech_summary": speech_summary,
            "body_language_summary": body_language_summary,
            "has_camera_data": has_any_camera,
        }

    # ─── Private Helpers ───────────────────────────────────────

    @staticmethod
    def _scale_10_to_100(score_1_10: int) -> float:
        """Convert a 1-10 LLM score to 0-100 scale."""
        clamped = max(1, min(10, score_1_10))
        return (clamped - 1) * (100 / 9)

    def _get_grade(self, score: int) -> str:
        """Map numeric score to letter grade."""
        for threshold, grade in self.GRADE_MAP:
            if score >= threshold:
                return grade
        return "F"

    @staticmethod
    def _dim_to_human(key: str) -> str:
        """Convert dimension key to human-readable label."""
        mapping = {
            "content_relevance": "Strong content relevance",
            "technical_depth": "Technical depth",
            "communication_clarity": "Clear communication",
            "specific_examples": "Use of specific examples",
            "speech_pace": "Speech pacing",
            "verbal_confidence": "Verbal confidence",
            "filler_control": "Filler word control",
            "star_method_usage": "STAR method usage",
            "eye_contact": "Eye contact",
            "body_language": "Body language",
        }
        return mapping.get(key, key.replace("_", " ").title())

    @staticmethod
    def _empty_session_report() -> Dict:
        """Return empty session report."""
        return {
            "total_questions": 0,
            "avg_overall_score": 0,
            "score_trend": [],
            "grade": "N/A",
            "improving": False,
            "dimension_averages": {},
            "strengths": [],
            "improvements": [],
            "speech_summary": {"avg_wpm": 0, "total_fillers": 0, "most_common_filler": ""},
            "body_language_summary": {},
            "has_camera_data": False,
        }
