"""Non-blocking audio alert manager and browser WAV generator with cooldown support."""

import io
import logging
import threading
import time
from typing import Dict
import wave

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional runtime dependency fallback
    sd = None

logger = logging.getLogger(__name__)


def _build_tone(frequency_hz: float, duration_s: float, sample_rate: int = 22050) -> np.ndarray:
    """Generate a smooth sine-wave tone with fade-in/out to avoid clicks."""
    t = np.linspace(0.0, duration_s, int(sample_rate * duration_s), endpoint=False)
    wave_samples = 0.35 * np.sin(2.0 * np.pi * frequency_hz * t)
    fade_samples = max(1, int(0.015 * sample_rate))
    envelope = np.ones_like(wave_samples)
    envelope[:fade_samples] = np.linspace(0.0, 1.0, fade_samples)
    envelope[-fade_samples:] = np.linspace(1.0, 0.0, fade_samples)
    return (wave_samples * envelope).astype(np.float32)


def build_alert_samples(event_type: str, sample_rate: int = 22050) -> np.ndarray:
    """Return float32 audio samples for the requested fatigue alert type."""
    if event_type == "YAWNING":
        return _build_tone(587.33, 0.22, sample_rate)
    single_high = _build_tone(880.0, 0.14, sample_rate)
    gap = np.zeros(int(0.06 * sample_rate), dtype=np.float32)
    return np.concatenate([single_high, gap, single_high])


def build_wav_bytes(event_type: str, sample_rate: int = 22050) -> bytes:
    """Encode an alert tone into WAV bytes for browser playback (e.g., st.audio)."""
    samples = build_alert_samples(event_type, sample_rate=sample_rate)
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class AlertManager:
    """Plays non-blocking audio alerts with per-event cooldown."""

    SAMPLE_RATE = 22050

    def __init__(self, enabled: bool = True, cooldown_seconds: float = 2.5) -> None:
        self.enabled = enabled
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._audio_unavailable_logged = False

        self._tones = {
            "DROWSY": build_alert_samples("DROWSY", self.SAMPLE_RATE),
            "YAWNING": build_alert_samples("YAWNING", self.SAMPLE_RATE),
        }

    @property
    def muted(self) -> bool:
        return not self.enabled

    def toggle_mute(self) -> bool:
        """Toggle mute state and return the new `muted` boolean."""
        self.enabled = not self.enabled
        return self.muted

    def trigger(self, event_type: str) -> bool:
        """
        Trigger an alert sound for `event_type` ("DROWSY" or "YAWNING") if allowed.

        Returns True if the alert fired (outside cooldown and not muted).
        """
        if not self.enabled:
            return False

        now = time.monotonic()
        with self._lock:
            last = self._last_trigger.get(event_type, 0.0)
            if now - last < self.cooldown_seconds:
                return False
            self._last_trigger[event_type] = now

        tone = self._tones.get(event_type, self._tones["DROWSY"])
        threading.Thread(target=self._play_async, args=(tone,), daemon=True).start()
        return True

    def _play_async(self, samples: np.ndarray) -> None:
        if sd is None:
            print("\a", end="", flush=True)
            return
        try:
            sd.play(samples, samplerate=self.SAMPLE_RATE, blocking=True)
        except Exception as exc:
            if not self._audio_unavailable_logged:
                logger.warning("Audio playback unavailable (%s); falling back to terminal bell.", exc)
                self._audio_unavailable_logged = True
            print("\a", end="", flush=True)
