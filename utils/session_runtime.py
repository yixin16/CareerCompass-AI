"""Per-session filesystem layout for the Streamlit application."""

from dataclasses import dataclass
from pathlib import Path
import re

from config import SESSIONS_DIR


_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,128}$")


@dataclass(frozen=True)
class SessionRuntimePaths:
    """All mutable artifacts owned by one browser session."""

    root: Path
    uploads: Path
    audio: Path
    output: Path
    market_snapshots: Path
    resume_versions: Path

    @classmethod
    def create(
        cls,
        session_id: str,
        sessions_root: Path = SESSIONS_DIR,
    ) -> "SessionRuntimePaths":
        if not _SESSION_ID_PATTERN.fullmatch(session_id or ""):
            raise ValueError("Invalid runtime session identifier")

        root = Path(sessions_root).resolve() / session_id
        sessions_root_resolved = Path(sessions_root).resolve()
        if root.parent != sessions_root_resolved:
            raise ValueError("Session path escaped the runtime root")

        paths = cls(
            root=root,
            uploads=root / "uploads",
            audio=root / "audio",
            output=root / "output",
            market_snapshots=root / "market_snapshots",
            resume_versions=root / "resume_versions.json",
        )
        for directory in (
            paths.root,
            paths.uploads,
            paths.audio,
            paths.output,
            paths.market_snapshots,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return paths
