"""
Camera Stream — WebRTC Video Processor Bridge
Connects streamlit-webrtc webcam feed to CameraAnalyzer for real-time analysis.

Requires: streamlit-webrtc, mediapipe, opencv-python-headless
"""

import logging
import threading
from typing import Dict, Optional

logger = logging.getLogger("app_logger")

# Optional imports
try:
    import av
    import numpy as np
    from streamlit_webrtc import VideoProcessorBase
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False
    # Stub base class so the module can be imported without streamlit-webrtc
    class VideoProcessorBase:
        pass

try:
    from core.camera_analyzer import (
        CameraAnalyzer,
        get_camera_unavailable_reason,
        is_camera_available,
    )
except ImportError:
    CameraAnalyzer = None
    def is_camera_available():
        return False
    def get_camera_unavailable_reason():
        return "Camera analysis dependencies are not installed."


class InterviewVideoProcessor(VideoProcessorBase):
    """
    WebRTC video processor that runs CameraAnalyzer on each webcam frame.

    - Processes every Nth frame to maintain performance (~10 FPS analysis on CPU)
    - Draws an overlay with real-time feedback indicators
    - Stores latest analysis in a thread-safe buffer for the Streamlit main thread
    """

    ANALYZE_EVERY_N_FRAMES = 3  # Analyze every 3rd frame for performance

    def __init__(self):
        self._analyzer: Optional[CameraAnalyzer] = None
        self._frame_count = 0
        self._latest_analysis: Dict = {}
        self._lock = threading.Lock()

        # Initialize camera analyzer
        if is_camera_available():
            try:
                self._analyzer = CameraAnalyzer()
                logger.info("📸 CameraAnalyzer initialized in video processor")
            except Exception as e:
                logger.warning(f"CameraAnalyzer init failed: {e}")
                self._analyzer = None

    def recv(self, frame):
        """
        Called by streamlit-webrtc for each incoming video frame.

        Args:
            frame: av.VideoFrame from the webcam

        Returns:
            av.VideoFrame with overlay drawn
        """
        img = frame.to_ndarray(format="bgr24")
        self._frame_count += 1

        analysis = {}

        # Analyze every Nth frame
        if self._analyzer and self._frame_count % self.ANALYZE_EVERY_N_FRAMES == 0:
            try:
                analysis = self._analyzer.analyze_frame(img)

                # Draw overlay on frame
                img = self._analyzer.draw_overlay(img, analysis)

                # Store for main thread to read
                with self._lock:
                    self._latest_analysis = analysis
            except Exception as e:
                logger.debug(f"Frame analysis error: {e}")
        elif self._latest_analysis:
            # Redraw overlay from latest analysis for non-analyzed frames
            if self._analyzer:
                img = self._analyzer.draw_overlay(img, self._latest_analysis)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def get_latest_analysis(self) -> Dict:
        """Thread-safe read of the latest frame analysis."""
        with self._lock:
            return dict(self._latest_analysis)

    def get_session_summary(self) -> Dict:
        """Get aggregated session metrics from the CameraAnalyzer."""
        if self._analyzer:
            return self._analyzer.get_session_summary()
        return {}

    def release(self):
        """Cleanup resources."""
        if self._analyzer:
            self._analyzer.release()


def is_camera_supported() -> bool:
    """Check if all camera dependencies are available."""
    return WEBRTC_AVAILABLE and is_camera_available()


def camera_support_reason() -> str:
    if not WEBRTC_AVAILABLE:
        return "streamlit-webrtc or its video dependencies are not installed."
    return get_camera_unavailable_reason()
