import json
import os
from datetime import datetime, timezone


DEFAULT_LOG_PATH = "pipeline_logs.json"


def _now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _elapsed_seconds(start: str, end: str) -> float:
    """Compute the elapsed seconds between two ISO 8601 timestamps."""
    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)
    return (end_dt - start_dt).total_seconds()


class PipelineLogger:
    """Records per-action, per-video, and whole-pipeline timing to a JSON log."""

    def __init__(self, log_path: str = DEFAULT_LOG_PATH):
        self.log_path = log_path
        self._data: dict = {
            "pipeline_start": None,
            "pipeline_end": None,
            "pipeline_total_seconds": None,
            "videos": [],
        }
        self._current_video: dict | None = None
        self._current_action: dict | None = None

    def start_pipeline(self) -> None:
        self._data["pipeline_start"] = _now_iso()
        self._save()

    def end_pipeline(self) -> None:
        self._data["pipeline_end"] = _now_iso()
        self._data["pipeline_total_seconds"] = _elapsed_seconds(
            self._data["pipeline_start"], self._data["pipeline_end"]
        )
        self._save()

    def start_video(self, video_path: str, title: str) -> None:
        self._current_video = {
            "video_path": video_path,
            "title": title,
            "start_time": _now_iso(),
            "end_time": None,
            "total_seconds": None,
            "actions": [],
        }

    def end_video(self) -> None:
        if self._current_video is None:
            return
        self._current_video["end_time"] = _now_iso()
        self._current_video["total_seconds"] = _elapsed_seconds(
            self._current_video["start_time"], self._current_video["end_time"]
        )
        self._data["videos"].append(self._current_video)
        self._current_video = None
        self._save()

    def start_action(self, name: str, details: dict | None = None) -> None:
        self._current_action = {
            "name": name,
            "start_time": _now_iso(),
            "end_time": None,
            "total_seconds": None,
            "details": details or {},
        }

    def end_action(self, details: dict | None = None) -> None:
        if self._current_action is None:
            return
        self._current_action["end_time"] = _now_iso()
        self._current_action["total_seconds"] = _elapsed_seconds(
            self._current_action["start_time"], self._current_action["end_time"]
        )
        if details:
            self._current_action["details"].update(details)
        if self._current_video is not None:
            self._current_video["actions"].append(self._current_action)
        self._current_action = None
        self._save()

    def _save(self) -> None:
        """Persist the current log state to disk."""
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)

    def get_log(self) -> dict:
        return self._data
