"""Clean CSV and application logging for driver fatigue events."""

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List


CSV_HEADERS = [
    "timestamp",
    "source",
    "event_type",
    "ear",
    "mar",
    "status",
    "details",
]


def setup_app_logger(log_dir: Path) -> logging.Logger:
    """Configure console + file logging once and return the package logger."""
    log_dir.mkdir(parents=True, exist_ok=True)
    app_logger = logging.getLogger("drowsiness_detector")
    if app_logger.handlers:
        return app_logger

    app_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")

    file_handler = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    app_logger.addHandler(file_handler)
    app_logger.addHandler(stream_handler)
    return app_logger


class EventLogger:
    """Persists drowsiness, yawning, and image-inspection events to CSV."""

    def __init__(self, log_dir: Path = Path("logs")) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "drowsiness_events.csv"
        self.logger = setup_app_logger(self.log_dir)
        self._ensure_csv_header()

    def _ensure_csv_header(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(CSV_HEADERS)

    def log_event(
        self,
        source: str,
        event_type: str,
        ear: float,
        mar: float,
        status: str,
        details: str = "",
    ) -> None:
        """Append a single fatigue event row to CSV and log it cleanly."""
        timestamp = datetime.now().isoformat(timespec="seconds")
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    timestamp,
                    source,
                    event_type,
                    f"{ear:.4f}",
                    f"{mar:.4f}",
                    status,
                    details,
                ]
            )
        self.logger.info(
            "[%s] %s | status=%s | EAR=%.3f | MAR=%.3f%s",
            source,
            event_type,
            status,
            ear,
            mar,
            f" | {details}" if details else "",
        )

    def read_recent_events(self, limit: int = 25) -> List[Dict[str, str]]:
        """Return up to `limit` most recent CSV event records (newest first)."""
        if not self.csv_path.exists():
            return []
        with self.csv_path.open("r", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        return list(reversed(rows[-limit:]))
