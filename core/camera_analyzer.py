"""
Camera Analyzer — MediaPipe Face & Body Analysis
Extracts behavioral signals (eye contact, posture, expressions, fidgeting)
from webcam frames during mock interviews.

Requires: mediapipe, opencv-python-headless (optional — graceful fallback)
"""

import time
import math
import logging
from typing import Dict, List, Optional, Tuple
from collections import deque

logger = logging.getLogger("app_logger")

# Optional imports are loaded only when support is checked or the analyzer starts.
np = None
cv2 = None
mp = None
CAMERA_AVAILABLE = None
CAMERA_UNAVAILABLE_REASON = ""


def is_camera_available() -> bool:
    """Validate both package presence and the legacy MediaPipe Solutions API."""
    global np, cv2, mp, CAMERA_AVAILABLE, CAMERA_UNAVAILABLE_REASON
    if CAMERA_AVAILABLE is not None:
        return CAMERA_AVAILABLE

    try:
        import numpy as numpy_module
        import cv2 as cv2_module
        import mediapipe as mediapipe_module

        solutions = getattr(mediapipe_module, "solutions", None)
        if solutions is None or not hasattr(solutions, "face_mesh") or not hasattr(solutions, "pose"):
            raise AttributeError(
                "installed MediaPipe build does not provide solutions.face_mesh and solutions.pose"
            )

        np = numpy_module
        cv2 = cv2_module
        mp = mediapipe_module
        CAMERA_AVAILABLE = True
        CAMERA_UNAVAILABLE_REASON = ""
    except (ImportError, AttributeError) as exc:
        CAMERA_AVAILABLE = False
        CAMERA_UNAVAILABLE_REASON = str(exc)
        logger.debug(f"Camera analysis unavailable: {exc}")
    return CAMERA_AVAILABLE


def get_camera_unavailable_reason() -> str:
    """Return a user-facing diagnostic after camera support has been checked."""
    is_camera_available()
    return CAMERA_UNAVAILABLE_REASON


class CameraAnalyzer:
    """
    Analyzes webcam frames for interview body language signals.
    Uses MediaPipe Face Mesh (468 landmarks) and Pose (33 landmarks).

    Thread-safe: designed to be called from a WebRTC video processor thread.
    """

    # Key landmark indices (MediaPipe Face Mesh)
    # Iris landmarks (468-472 left, 473-477 right) available in refined mode
    NOSE_TIP = 1
    CHIN = 152
    LEFT_EAR = 234
    RIGHT_EAR = 454
    LEFT_EYE_INNER = 133
    RIGHT_EYE_INNER = 362
    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263
    LEFT_MOUTH = 61
    RIGHT_MOUTH = 291
    TOP_LIP = 13
    BOTTOM_LIP = 14
    LEFT_BROW_INNER = 107
    RIGHT_BROW_INNER = 336
    LEFT_BROW_OUTER = 70
    RIGHT_BROW_OUTER = 300

    # Pose landmarks
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24

    def __init__(self, buffer_seconds: int = 120):
        """
        Args:
            buffer_seconds: How many seconds of frame data to keep for session summary.
        """
        if not is_camera_available():
            raise ImportError(
                "Camera analysis is unavailable. "
                f"{CAMERA_UNAVAILABLE_REASON or 'Install a MediaPipe build with the Solutions API.'}"
            )

        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_pose = mp.solutions.pose

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,  # Enables iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=0,  # Lightweight for real-time
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Session data buffers (rolling window)
        max_frames = buffer_seconds * 10  # ~10 FPS analysis
        self._eye_contact_buffer = deque(maxlen=max_frames)
        self._expression_buffer = deque(maxlen=max_frames)
        self._posture_buffer = deque(maxlen=max_frames)
        self._movement_buffer = deque(maxlen=max_frames)
        self._fidget_buffer = deque(maxlen=max_frames)

        # Previous frame state for movement tracking
        self._prev_nose_pos = None
        self._prev_wrist_left = None
        self._prev_wrist_right = None
        self._prev_shoulder_center = None

        # Attention drift tracking
        self._off_center_start = None
        self._attention_drift_count = 0

        self._frame_count = 0
        self._start_time = time.time()

    def analyze_frame(self, frame) -> Dict:
        """
        Analyze a single webcam frame for behavioral signals.

        Args:
            frame: numpy array (BGR format from OpenCV/WebRTC)

        Returns:
            Dictionary with per-frame analysis results.
        """
        self._frame_count += 1
        result = {
            "face_detected": False,
            "eye_contact": False,
            "head_pose": "unknown",
            "facial_expression": "unknown",
            "attention_drift": False,
            "posture": "unknown",
            "movement_level": 0.0,
            "fidget_detected": False,
        }

        if frame is None:
            return result

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- Face Mesh Analysis ---
        face_results = self.face_mesh.process(rgb_frame)

        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            result["face_detected"] = True

            # Extract key points
            landmarks = face_landmarks.landmark

            # Eye contact estimation
            eye_contact = self._estimate_eye_contact(landmarks, w, h)
            result["eye_contact"] = eye_contact
            self._eye_contact_buffer.append(eye_contact)

            # Head pose
            head_pose = self._estimate_head_pose(landmarks, w, h)
            result["head_pose"] = head_pose

            # Facial expression
            expression = self._classify_expression(landmarks)
            result["facial_expression"] = expression
            self._expression_buffer.append(expression)

            # Attention drift
            drift = self._check_attention_drift(eye_contact)
            result["attention_drift"] = drift

            # Movement tracking (face position)
            nose = landmarks[self.NOSE_TIP]
            nose_pos = (nose.x * w, nose.y * h)
            if self._prev_nose_pos is not None:
                dx = nose_pos[0] - self._prev_nose_pos[0]
                dy = nose_pos[1] - self._prev_nose_pos[1]
                movement = math.sqrt(dx * dx + dy * dy)
                result["movement_level"] = movement
                self._movement_buffer.append(movement)
            self._prev_nose_pos = nose_pos

        # --- Pose Analysis ---
        pose_results = self.pose.process(rgb_frame)

        if pose_results.pose_landmarks:
            pose_lm = pose_results.pose_landmarks.landmark

            # Posture
            posture = self._evaluate_posture(pose_lm, w, h)
            result["posture"] = posture
            self._posture_buffer.append(posture)

            # Fidget detection (wrist movement)
            fidget = self._detect_fidget(pose_lm, w, h)
            result["fidget_detected"] = fidget
            self._fidget_buffer.append(fidget)

        return result

    def get_session_summary(self) -> Dict:
        """
        Compute aggregated behavioral metrics over the entire interview session.
        Called when the interview ends.

        Returns:
            Dictionary with session-level averages and scores.
        """
        elapsed = max(time.time() - self._start_time, 1)

        # Eye contact percentage
        if self._eye_contact_buffer:
            eye_contact_pct = (sum(self._eye_contact_buffer) / len(self._eye_contact_buffer)) * 100
        else:
            eye_contact_pct = 0

        # Head stability (inverse of average movement)
        if self._movement_buffer:
            avg_movement = sum(self._movement_buffer) / len(self._movement_buffer)
            # Normalize: 0 movement = 1.0 stability, 20px+ movement = 0.0
            head_stability = max(0.0, min(1.0, 1.0 - (avg_movement / 20.0)))
        else:
            head_stability = 0.5

        # Dominant expression
        if self._expression_buffer:
            from collections import Counter
            counter = Counter(self._expression_buffer)
            dominant_expression = counter.most_common(1)[0][0]
            smile_count = counter.get("smiling", 0)
            smile_freq = (smile_count / max(len(self._expression_buffer), 1)) * (60 / max(elapsed, 1)) * len(self._expression_buffer)
        else:
            dominant_expression = "unknown"
            smile_freq = 0

        # Posture score
        if self._posture_buffer:
            good_posture = sum(1 for p in self._posture_buffer if p == "good")
            posture_score = (good_posture / len(self._posture_buffer)) * 100
        else:
            posture_score = 50

        # Fidget count
        fidget_count = sum(1 for f in self._fidget_buffer if f)

        # Movement stability
        movement_stability = head_stability

        # Attention score (inverse of drift count)
        attention_score = max(0, 100 - self._attention_drift_count * 15)

        # Overall body language composite
        overall = (
            (eye_contact_pct / 100) * 0.30
            + (posture_score / 100) * 0.20
            + head_stability * 0.15
            + (max(0, 100 - fidget_count * 10) / 100) * 0.15
            + (attention_score / 100) * 0.20
        ) * 100

        return {
            "eye_contact_pct": round(eye_contact_pct, 1),
            "avg_head_stability": round(head_stability, 2),
            "dominant_expression": dominant_expression,
            "smile_frequency": round(smile_freq, 1),
            "posture_score": round(posture_score, 1),
            "fidget_count": fidget_count,
            "attention_drift_count": self._attention_drift_count,
            "movement_stability": round(movement_stability, 2),
            "overall_body_language_score": round(overall, 1),
            "frames_analyzed": self._frame_count,
            "session_duration_sec": round(elapsed, 1),
        }

    def draw_overlay(self, frame, analysis: Dict):
        """
        Draw a minimal feedback overlay on the webcam frame.

        Args:
            frame: The original frame (BGR numpy array)
            analysis: The result dict from analyze_frame()

        Returns:
            Frame with overlay drawn.
        """
        if frame is None:
            return frame

        h, w = frame.shape[:2]

        # Eye contact indicator (top-left dot)
        color = (0, 200, 0) if analysis.get("eye_contact") else (0, 0, 200)
        cv2.circle(frame, (30, 30), 12, color, -1)
        label = "Eye Contact" if analysis.get("eye_contact") else "Look at Camera"
        cv2.putText(frame, label, (50, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Posture indicator (top-right)
        posture = analysis.get("posture", "unknown")
        posture_color = (0, 200, 0) if posture == "good" else (0, 165, 255) if posture == "slouching" else (0, 0, 200)
        cv2.putText(frame, f"Posture: {posture}", (w - 200, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, posture_color, 1)

        # Expression (bottom-left)
        expr = analysis.get("facial_expression", "unknown")
        cv2.putText(frame, f"Expression: {expr}", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # Fidget warning
        if analysis.get("fidget_detected"):
            cv2.putText(frame, "! Fidget Detected", (w - 200, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        return frame

    # ─── Private Analysis Methods ──────────────────────────────

    def _estimate_eye_contact(self, landmarks, w: int, h: int) -> bool:
        """
        Estimate if the user is looking at the camera.
        Uses the relative position of iris center vs eye boundaries.
        """
        try:
            # Left eye iris center (landmark 468 in refined mode)
            left_iris = landmarks[468]
            left_inner = landmarks[self.LEFT_EYE_INNER]
            left_outer = landmarks[self.LEFT_EYE_OUTER]

            right_iris = landmarks[473]
            right_inner = landmarks[self.RIGHT_EYE_INNER]
            right_outer = landmarks[self.RIGHT_EYE_OUTER]

            # Calculate iris position ratio (0=outer, 1=inner)
            left_range = left_inner.x - left_outer.x
            right_range = right_outer.x - right_inner.x

            if abs(left_range) < 0.001 or abs(right_range) < 0.001:
                return False

            left_ratio = (left_iris.x - left_outer.x) / left_range
            right_ratio = (right_iris.x - right_inner.x) / right_range

            # Center gaze = ratio around 0.4-0.6
            left_centered = 0.3 <= left_ratio <= 0.7
            right_centered = 0.3 <= right_ratio <= 0.7

            return left_centered and right_centered
        except (IndexError, AttributeError):
            return False

    def _estimate_head_pose(self, landmarks, w: int, h: int) -> str:
        """Estimate head direction from nose/ear/chin landmarks."""
        try:
            nose = landmarks[self.NOSE_TIP]
            left_ear = landmarks[self.LEFT_EAR]
            right_ear = landmarks[self.RIGHT_EAR]
            chin = landmarks[self.CHIN]

            # Yaw: nose position relative to ears
            ear_midpoint_x = (left_ear.x + right_ear.x) / 2
            yaw_offset = nose.x - ear_midpoint_x

            # Pitch: nose-chin vertical distance ratio
            face_height = abs(chin.y - landmarks[10].y)  # 10 = forehead
            nose_chin_ratio = (nose.y - landmarks[10].y) / max(face_height, 0.001)

            if yaw_offset < -0.03:
                return "left"
            elif yaw_offset > 0.03:
                return "right"
            elif nose_chin_ratio > 0.55:
                return "down"
            else:
                return "forward"
        except (IndexError, AttributeError):
            return "unknown"

    def _classify_expression(self, landmarks) -> str:
        """Classify facial expression from lip and brow landmarks."""
        try:
            # Mouth openness
            top_lip = landmarks[self.TOP_LIP]
            bottom_lip = landmarks[self.BOTTOM_LIP]
            mouth_open = abs(bottom_lip.y - top_lip.y)

            # Smile: mouth width vs face width
            left_mouth = landmarks[self.LEFT_MOUTH]
            right_mouth = landmarks[self.RIGHT_MOUTH]
            mouth_width = abs(right_mouth.x - left_mouth.x)

            left_ear = landmarks[self.LEFT_EAR]
            right_ear = landmarks[self.RIGHT_EAR]
            face_width = abs(right_ear.x - left_ear.x)

            mouth_ratio = mouth_width / max(face_width, 0.001)

            # Brow raise (stress indicator)
            left_brow = landmarks[self.LEFT_BROW_INNER]
            left_eye = landmarks[self.LEFT_EYE_INNER]
            brow_eye_dist = abs(left_brow.y - left_eye.y)

            if mouth_open > 0.03:
                return "speaking"
            elif mouth_ratio > 0.42:
                return "smiling"
            elif brow_eye_dist < 0.02:
                return "stressed"
            else:
                return "neutral"
        except (IndexError, AttributeError):
            return "unknown"

    def _check_attention_drift(self, eye_contact: bool) -> bool:
        """Track if user has looked away from camera for >2 seconds."""
        if not eye_contact:
            if self._off_center_start is None:
                self._off_center_start = time.time()
            elif time.time() - self._off_center_start > 2.0:
                self._attention_drift_count += 1
                self._off_center_start = None  # Reset after counting
                return True
        else:
            self._off_center_start = None
        return False

    def _evaluate_posture(self, pose_landmarks, w: int, h: int) -> str:
        """Evaluate posture from shoulder alignment."""
        try:
            left_shoulder = pose_landmarks[self.LEFT_SHOULDER]
            right_shoulder = pose_landmarks[self.RIGHT_SHOULDER]

            # Shoulder level difference
            y_diff = abs(left_shoulder.y - right_shoulder.y)

            # Shoulder center position (are they leaning?)
            center_x = (left_shoulder.x + right_shoulder.x) / 2

            if y_diff > 0.05:
                return "leaning"
            elif center_x < 0.35 or center_x > 0.65:
                return "leaning"
            elif left_shoulder.visibility < 0.5 or right_shoulder.visibility < 0.5:
                return "unknown"
            else:
                return "good"
        except (IndexError, AttributeError):
            return "unknown"

    def _detect_fidget(self, pose_landmarks, w: int, h: int) -> bool:
        """Detect sudden hand/wrist movement (fidgeting)."""
        try:
            left_wrist = pose_landmarks[self.LEFT_WRIST]
            right_wrist = pose_landmarks[self.RIGHT_WRIST]

            lw = (left_wrist.x * w, left_wrist.y * h)
            rw = (right_wrist.x * w, right_wrist.y * h)

            fidget = False
            threshold = 15  # pixels

            if self._prev_wrist_left is not None:
                dl = math.sqrt((lw[0] - self._prev_wrist_left[0])**2 + (lw[1] - self._prev_wrist_left[1])**2)
                dr = math.sqrt((rw[0] - self._prev_wrist_right[0])**2 + (rw[1] - self._prev_wrist_right[1])**2)
                fidget = dl > threshold or dr > threshold

            self._prev_wrist_left = lw
            self._prev_wrist_right = rw

            return fidget
        except (IndexError, AttributeError, TypeError):
            return False

    def release(self):
        """Release MediaPipe resources."""
        try:
            self.face_mesh.close()
            self.pose.close()
        except Exception:
            pass
