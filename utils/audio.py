"""Audio helpers used by interview transcription and scoring."""

from io import BytesIO
import wave


def read_audio_bytes(audio_value) -> bytes:
    """Read an uploaded audio object without leaving its cursor consumed."""
    if isinstance(audio_value, (bytes, bytearray)):
        return bytes(audio_value)
    if hasattr(audio_value, "getvalue"):
        return bytes(audio_value.getvalue())
    if not hasattr(audio_value, "read"):
        raise TypeError("Unsupported audio value")

    original_position = audio_value.tell() if hasattr(audio_value, "tell") else None
    if hasattr(audio_value, "seek"):
        audio_value.seek(0)
    data = audio_value.read()
    if original_position is not None and hasattr(audio_value, "seek"):
        audio_value.seek(original_position)
    return bytes(data)


def wav_duration_seconds(audio_bytes: bytes) -> float:
    """Return precise PCM WAV duration, or zero for invalid/unsupported content."""
    if not audio_bytes:
        return 0.0
    try:
        with wave.open(BytesIO(audio_bytes), "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            if frame_rate <= 0:
                return 0.0
            return wav_file.getnframes() / frame_rate
    except (wave.Error, EOFError):
        return 0.0
