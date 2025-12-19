"""Audio capture and transcription utilities for Eva.

This module manages microphone recording and Whisper CPU transcription.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "float32"


class EvaListener:
    """Encapsulates audio capture, transcription, and JSONL logging."""

    def __init__(self, model_size: str = "tiny") -> None:
        self.model_size = model_size
        self._model: WhisperModel = self._load_model(model_size)
        self._stream: Optional[sd.InputStream] = None
        self._audio_chunks: List[np.ndarray] = []
        self._lock = threading.Lock()
        self.is_recording: bool = False
        self.input_samplerate = self._detect_input_samplerate()
        TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Model handling
    # ------------------------------------------------------------------
    def _load_model(self, model_size: str) -> WhisperModel:
        """Load a Whisper model for CPU-only inference."""
        return WhisperModel(model_size, device="cpu", compute_type="int8")

    def _detect_input_samplerate(self) -> int:
        """Detect the audio device's native sample rate."""
        try:
            device_info = sd.query_devices(kind="input")
            samplerate = int(device_info["default_samplerate"])
            if samplerate > 0:
                return samplerate
        except Exception as err:
            print(f"Samplerate detection warning: {err}")
        return TARGET_SAMPLE_RATE

    def set_model(self, model_size: str) -> None:
        """Hot swap the transcription model size."""
        if model_size == self.model_size:
            return
        self.model_size = model_size
        self._model = self._load_model(model_size)

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------
    def _get_today_log_file(self) -> str:
        today = datetime.now().strftime("%Y-%m-%d")
        return str(TRANSCRIPTS_DIR / f"{today}.jsonl")

    def _log_transcript(self, text: str, speaker: str = "user", timestamp: Optional[str] = None) -> None:
        entry = {
            "timestamp": timestamp or datetime.now().isoformat(),
            "speaker": speaker,
            "text": text,
        }
        log_file = self._get_today_log_file()
        with open(log_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def load_today_conversation(self) -> List[dict]:
        log_file = self._get_today_log_file()
        if not os.path.exists(log_file):
            return []
        history: List[dict] = []
        with open(log_file, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    history.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return history

    # ------------------------------------------------------------------
    # Recording lifecycle
    # ------------------------------------------------------------------
    def _audio_callback(self, indata, frames, time, status) -> None:  # pragma: no cover - realtime callback
        if status:
            print(f"Audio callback status: {status}")
        with self._lock:
            self._audio_chunks.append(indata.copy())

    def start_recording(self) -> None:
        """Begin capturing microphone audio until stop is called."""
        if self.is_recording:
            raise RuntimeError("Recording already in progress")

        self._audio_chunks = []
        self._stream = sd.InputStream(
            samplerate=self.input_samplerate,
            channels=CHANNELS,
            dtype=DTYPE,
            callback=self._audio_callback,
        )
        self._stream.start()
        self.is_recording = True

    def stop_recording_and_transcribe(self) -> Optional[str]:
        """Stop recording, transcribe the buffered audio, and log the transcript."""
        if not self.is_recording:
            return None

        assert self._stream is not None
        self._stream.stop()
        self._stream.close()
        self._stream = None
        self.is_recording = False

        with self._lock:
            if not self._audio_chunks:
                return None
            audio = np.concatenate(self._audio_chunks, axis=0).flatten()
            self._audio_chunks = []

        transcript = self._transcribe_audio(audio)
        if transcript:
            self._log_transcript(transcript)
            return transcript
        return None

    # ------------------------------------------------------------------
    # Transcription
    # ------------------------------------------------------------------
    def _transcribe_audio(self, audio: np.ndarray) -> str:
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if not np.any(np.abs(audio) > 1e-4):
            return ""

        if self.input_samplerate != TARGET_SAMPLE_RATE:
            audio = self._resample_audio(audio, self.input_samplerate, TARGET_SAMPLE_RATE)

        segments, _ = self._model.transcribe(audio, beam_size=1)
        text = "".join(segment.text for segment in segments).strip()
        return text

    @staticmethod
    def _resample_audio(audio: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
        """Basic linear resampling to match Whisper's expected rate."""
        if from_sr == to_sr or len(audio) == 0:
            return audio
        duration = len(audio) / from_sr
        target_length = max(1, int(duration * to_sr))
        old_indices = np.linspace(0, len(audio) - 1, num=len(audio))
        new_indices = np.linspace(0, len(audio) - 1, num=target_length)
        resampled = np.interp(new_indices, old_indices, audio)
        return resampled.astype(np.float32)


listener = EvaListener()


if __name__ == "__main__":  # Simple manual test
    import time

    print("Starting a short test recording for 3 seconds...")
    listener.start_recording()
    time.sleep(3)
    print("Stopping and transcribing...")
    result = listener.stop_recording_and_transcribe()
    print("Transcript:", result)
